import tensorflow as tf
import numpy as np

from lungs.i3d_keras import InceptionI3d


# =========================
# LOAD CHECKPOINT
# =========================
def load_ckpt(model_path):
    return tf.train.load_checkpoint(model_path)


# =========================
# ASSIGN
# =========================
def assign(model, ckpt_2d_path):
    reader = load_ckpt(ckpt_2d_path)

    for var_3d in model.variables:
        name_3d = var_3d.name.split(':')[0]

        if 'Logits' in name_3d:
            continue

        # ===== mapping tên GIỐNG CODE CŨ =====
        var_2d_name = name_3d.replace('RGB/inception_i3d', 'InceptionV1')
        var_2d_name = var_2d_name.replace('Conv3d', 'Conv2d')
        var_2d_name = var_2d_name.replace('kernel', 'weights')
        var_2d_name = var_2d_name.replace('bias', 'biases')
        var_2d_name = var_2d_name.replace('batch_normalization', 'BatchNorm')

        try:
            var_value = reader.get_tensor(var_2d_name)
        except Exception:
            print(f"[SKIP] {var_2d_name}")
            continue

        shape_3d = var_3d.shape
        shape_2d = var_value.shape

        # ===== inflate logic (GIỮ NGUYÊN) =====
        if len(shape_3d) == len(shape_2d) + 1:
            n = shape_3d[0]
            inflated = np.tile(
                np.expand_dims(var_value / n, axis=0),
                [n, 1, 1, 1, 1]
            )
            var_3d.assign(inflated)
        else:
            var_3d.assign(var_value.reshape(shape_3d))

        print(f"[OK] {name_3d}")


# =========================
# BUILD MODEL 
# =========================
def build_model(num_slices=145, volume_size=224, num_classes=2):
    model = InceptionI3d(
        num_classes=num_classes,
        spatial_squeeze=True,
        final_endpoint='Logits'
    )

    # dummy forward 
    dummy_input = tf.random.normal(
        (1, num_slices, volume_size, volume_size, 3)
    )
    model(dummy_input, training=False)

    return model


# =========================
# MAIN INFLATE FUNCTION
# =========================
def inflate_inception_v1_checkpoint_to_i3d(
    ckpt_2d,
    save_path,
    num_slices=145,
    volume_size=224,
    num_classes=2
):
    """
    TF2 version:
    Inflate từ InceptionV1 2D -> I3D Keras model
    """

    model = build_model(num_slices, volume_size, num_classes)

    assign(model, ckpt_2d)

    model.save_weights(save_path)

    print(f"\n✅ Saved I3D weights to: {save_path}")


# =========================
# INSPECT CHECKPOINT
# =========================
def inspect_checkpoint(ckpt):
    reader = tf.train.load_checkpoint(ckpt)
    var_map = reader.get_variable_to_shape_map()

    for key in var_map:
        print(key, var_map[key])