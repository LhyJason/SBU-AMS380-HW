import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt
import os
import numpy as np

# 确保使用GPU（如果有）
# print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))

#########################
# 配置参数
#########################
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
INITIAL_EPOCHS = 10
FINE_TUNE_EPOCHS = 10
FINE_TUNE_LR = 1e-5
FINE_TUNE_LAYERS = 20  # 微调时解冻多少层

#########################
# 加载数据集
#########################
(dataset_train, dataset_test), ds_info = tfds.load(
    "stanford_dogs",
    split=["train", "test"],
    shuffle_files=True,
    as_supervised=True,
    with_info=True,
)

num_classes = ds_info.features["label"].num_classes
print("Number of classes:", num_classes)

def format_image(image, label):
    image = tf.image.resize(image, IMG_SIZE)
    image = image / 255.0
    return image, label

train_ds = (
    dataset_train.map(format_image, num_parallel_calls=tf.data.experimental.AUTOTUNE)
    .cache()
    .shuffle(1000)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.experimental.AUTOTUNE)
)

test_ds = (
    dataset_test.map(format_image, num_parallel_calls=tf.data.experimental.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.experimental.AUTOTUNE)
)

#########################
# 构建模型
#########################
base_model = EfficientNetB0(
    include_top=False, weights="imagenet", input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)
)
base_model.trainable = False  # 初期训练时冻结base_model

inputs = keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)  # 可选的Dropout
outputs = layers.Dense(num_classes, activation="softmax")(x)
model = keras.Model(inputs, outputs)

model.compile(
    optimizer=keras.optimizers.Adam(),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

#########################
# 初步训练（仅训练新加入的层）
#########################
history = model.fit(train_ds, epochs=INITIAL_EPOCHS, validation_data=test_ds)

#########################
# 微调（Fine-tuning）
#########################
# 解冻base_model的后FINE_TUNE_LAYERS层
base_model.trainable = True
fine_tune_at = len(base_model.layers) - FINE_TUNE_LAYERS
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(FINE_TUNE_LR),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

total_epochs = INITIAL_EPOCHS + FINE_TUNE_EPOCHS
history_fine = model.fit(
    train_ds, epochs=total_epochs, initial_epoch=history.epoch[-1], validation_data=test_ds
)

#########################
# 模型评估
#########################
loss, accuracy = model.evaluate(test_ds)
print(f"Test accuracy: {accuracy*100:.2f}%")

#########################
# 对新图片进行预测
#########################
int2str = ds_info.features["label"].int2str

# 假设你有一个文件夹new_dog_images里有10张待预测的狗图片
new_images_dir = "new_dog_images"  # 请提前准备此文件夹和图片
if not os.path.exists(new_images_dir):
    print(f"Directory {new_images_dir} not found. Please place your images in this directory.")
else:
    new_images = [
        os.path.join(new_images_dir, fname)
        for fname in os.listdir(new_images_dir)
        if fname.lower().endswith(("jpg", "jpeg", "png"))
    ]

    def load_and_preprocess_image(image_path):
        img = tf.keras.preprocessing.image.load_img(image_path, target_size=IMG_SIZE)
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = tf.expand_dims(img_array, 0) / 255.0
        return img_array

    for img_path in new_images:
        img_array = load_and_preprocess_image(img_path)
        predictions = model.predict(img_array)
        predicted_class = np.argmax(predictions, axis=1)[0]
        breed_name = int2str(predicted_class)
        print(f"Image: {img_path} -> Predicted Breed: {breed_name}")

    # 可视化预测结果
    for img_path in new_images:
        img_array = load_and_preprocess_image(img_path)
        predictions = model.predict(img_array)
        predicted_class = np.argmax(predictions, axis=1)[0]
        breed_name = int2str(predicted_class)

        plt.figure()
        plt.imshow(tf.keras.preprocessing.image.load_img(img_path))
        plt.title(f"Predicted: {breed_name}")
        plt.axis("off")
        plt.show()

