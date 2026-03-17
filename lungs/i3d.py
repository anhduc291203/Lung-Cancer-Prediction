import tensorflow as tf
from tensorflow.keras import layers


class Unit3D(layers.Layer):
    def __init__(self,
                 output_channels,
                 kernel_shape=(1, 1, 1),
                 stride=(1, 1, 1),
                 activation_fn=tf.nn.relu,
                 use_batch_norm=True,
                 use_bias=False,
                 name='unit_3d'):
        super(Unit3D, self).__init__(name=name)

        self.conv = layers.Conv3D(
            filters=output_channels,
            kernel_size=kernel_shape,
            strides=stride,
            padding='same',
            use_bias=use_bias
        )

        self.use_bn = use_batch_norm
        if use_batch_norm:
            self.bn = layers.BatchNormalization()

        self.activation_fn = activation_fn

    def call(self, inputs, training=False):
        net = self.conv(inputs)
        if self.use_bn:
            net = self.bn(net, training=training)
        if self.activation_fn is not None:
            net = self.activation_fn(net)
        return net


class InceptionI3d(tf.keras.Model):

    VALID_ENDPOINTS = (
        'Conv3d_1a_7x7',
        'MaxPool3d_2a_3x3',
        'Conv3d_2b_1x1',
        'Conv3d_2c_3x3',
        'MaxPool3d_3a_3x3',
        'Mixed_3b',
        'Mixed_3c',
        'MaxPool3d_4a_3x3',
        'Mixed_4b',
        'Mixed_4c',
        'Mixed_4d',
        'Mixed_4e',
        'Mixed_4f',
        'MaxPool3d_5a_2x2',
        'Mixed_5b',
        'Mixed_5c',
        'Logits',
        'Predictions',
    )

    def __init__(self,
                 num_classes=400,
                 spatial_squeeze=True,
                 final_endpoint='Logits',
                 name='inception_i3d'):

        super(InceptionI3d, self).__init__(name=name)

        if final_endpoint not in self.VALID_ENDPOINTS:
            raise ValueError('Unknown final endpoint %s' % final_endpoint)

        self._num_classes = num_classes
        self._spatial_squeeze = spatial_squeeze
        self._final_endpoint = final_endpoint

    def call(self, inputs, training=False, dropout_keep_prob=1.0):

        net = inputs
        end_points = {}

        # --- Conv3d_1a_7x7 ---
        end_point = 'Conv3d_1a_7x7'
        net = Unit3D(64, [7,7,7], stride=[2,2,2], name=end_point)(net, training)
        end_points[end_point] = net
        if self._final_endpoint == end_point: return net, end_points

        # --- MaxPool3d_2a_3x3 ---
        end_point = 'MaxPool3d_2a_3x3'
        net = tf.nn.max_pool3d(net, [1,1,3,3,1], [1,1,2,2,1], padding='SAME')
        end_points[end_point] = net
        if self._final_endpoint == end_point: return net, end_points

        # --- Conv3d_2b ---
        end_point = 'Conv3d_2b_1x1'
        net = Unit3D(64, [1,1,1], name=end_point)(net, training)
        end_points[end_point] = net
        if self._final_endpoint == end_point: return net, end_points

        # --- Conv3d_2c ---
        end_point = 'Conv3d_2c_3x3'
        net = Unit3D(192, [3,3,3], name=end_point)(net, training)
        end_points[end_point] = net
        if self._final_endpoint == end_point: return net, end_points

        # --- MaxPool ---
        end_point = 'MaxPool3d_3a_3x3'
        net = tf.nn.max_pool3d(net, [1,1,3,3,1], [1,1,2,2,1], padding='SAME')
        end_points[end_point] = net
        if self._final_endpoint == end_point: return net, end_points

        # ========== MIXED BLOCK TEMPLATE ==========
        def inception_block(net, filters, name):
            b0 = Unit3D(filters[0], [1,1,1])(net, training)

            b1 = Unit3D(filters[1], [1,1,1])(net, training)
            b1 = Unit3D(filters[2], [3,3,3])(b1, training)

            b2 = Unit3D(filters[3], [1,1,1])(net, training)
            b2 = Unit3D(filters[4], [3,3,3])(b2, training)

            b3 = tf.nn.max_pool3d(net, [1,3,3,3,1], [1,1,1,1,1], padding='SAME')
            b3 = Unit3D(filters[5], [1,1,1])(b3, training)

            return tf.concat([b0, b1, b2, b3], axis=-1)

        # --- Mixed_3b ---
        end_point = 'Mixed_3b'
        net = inception_block(net, [64,96,128,16,32,32], end_point)
        end_points[end_point] = net
        if self._final_endpoint == end_point: return net, end_points

        # --- Mixed_3c ---
        end_point = 'Mixed_3c'
        net = inception_block(net, [128,128,192,32,96,64], end_point)
        end_points[end_point] = net
        if self._final_endpoint == end_point: return net, end_points

        # --- MaxPool ---
        end_point = 'MaxPool3d_4a_3x3'
        net = tf.nn.max_pool3d(net, [1,3,3,3,1], [1,2,2,2,1], padding='SAME')
        end_points[end_point] = net
        if self._final_endpoint == end_point: return net, end_points

        # --- Mixed 4/5 giữ nguyên ---
        configs = [
            ('Mixed_4b', [192,96,208,16,48,64]),
            ('Mixed_4c', [160,112,224,24,64,64]),
            ('Mixed_4d', [128,128,256,24,64,64]),
            ('Mixed_4e', [112,144,288,32,64,64]),
            ('Mixed_4f', [256,160,320,32,128,128]),
        ]

        for name, f in configs:
            net = inception_block(net, f, name)
            end_points[name] = net
            if self._final_endpoint == name: return net, end_points

        # --- MaxPool ---
        end_point = 'MaxPool3d_5a_2x2'
        net = tf.nn.max_pool3d(net, [1,2,2,2,1], [1,2,2,2,1], padding='SAME')
        end_points[end_point] = net
        if self._final_endpoint == end_point: return net, end_points

        # --- Mixed 5 ---
        net = inception_block(net, [256,160,320,32,128,128], 'Mixed_5b')
        net = inception_block(net, [384,192,384,48,128,128], 'Mixed_5c')

        # --- Logits ---
        net = tf.nn.avg_pool3d(net, [1,2,7,7,1], [1,1,1,1,1], padding='VALID')
        net = tf.nn.dropout(net, rate=1 - dropout_keep_prob)

        logits = Unit3D(
            self._num_classes,
            [1,1,1],
            activation_fn=None,
            use_batch_norm=False,
            use_bias=True
        )(net, training)

        if self._spatial_squeeze:
            logits = tf.squeeze(logits, [2,3])

        averaged_logits = tf.reduce_mean(logits, axis=1)
        end_points['Logits'] = averaged_logits

        if self._final_endpoint == 'Logits':
            return averaged_logits, end_points

        predictions = tf.nn.softmax(averaged_logits)
        end_points['Predictions'] = predictions

        return predictions, end_points