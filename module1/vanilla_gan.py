import tensorflow as tf
from module1.generator import build_generator
from module1.discriminator import build_discriminator


def build_vanilla_gan():
    # Create generator and discriminator
    generator = build_generator()
    discriminator = build_discriminator()

    # Compile discriminator
    discriminator.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0002, beta_1=0.5),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    # Freeze discriminator when training GAN
    discriminator.trainable = False

    # GAN input (noise)
    noise = tf.keras.Input(shape=(100,))
    generated_image = generator(noise)

    # GAN output
    validity = discriminator(generated_image)

    # Build GAN model
    gan = tf.keras.Model(
        inputs=noise,
        outputs=validity,
        name="Vanilla_GAN"
    )

    # Compile GAN
    gan.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0002, beta_1=0.5),
        loss='binary_crossentropy'
    )

    return generator, discriminator, gan
