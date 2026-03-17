VERBOSE_TF = False
import os
if not VERBOSE_TF:
    import warnings
    warnings.filterwarnings('ignore', category=FutureWarning)
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    import tensorflow as tf
else:
    import tensorflow as tf

from random import shuffle
import numpy as np
import argparse
from time import time, strftime
from tqdm import tqdm
from os.path import join
from collections import defaultdict
from sklearn.metrics import roc_auc_score
from datetime import date
from pathlib import Path

from lungs.preprocess import preprocess, walk_dicom_dirs, walk_np_files
from lungs import utils
from lungs.i3d_keras import InceptionI3d   


class I3dForCTVolumes:
    def __init__(self, args):
        self.args = args
        self.slice_size = 224

        self.global_step = tf.Variable(0, trainable=False, dtype=tf.int64)

        # ===== MODEL =====
        self.model = InceptionI3d(
            num_classes=2,
            spatial_squeeze=True,
            final_endpoint='Predictions'
        )

        dummy = tf.random.normal(
            (1, self.args['num_slices'], self.slice_size, self.slice_size, 3)
        )
        _, end_points = self.model(dummy, training=False)

        self.logits = end_points['Logits']
        self.preds = end_points['Predictions']

        # ===== OPTIMIZER =====
        self.lr = tf.keras.optimizers.schedules.ExponentialDecay(
            self.args['lr'],
            decay_steps=5000,
            decay_rate=0.1,
            staircase=True
        )
        self.optimizer = tf.keras.optimizers.Adam(self.lr)

    @tf.function
    def train_step(self, volume_batch, labels_batch):
        with tf.GradientTape() as tape:
            _, end_points = self.model(volume_batch, training=True)
            logits = end_points['Logits']
            loss = utils.cross_entropy_loss(logits, labels_batch)

        grads = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))

        preds = end_points['Predictions']
        acc = utils.accuracy(logits, labels_batch)

        return loss, acc, preds

    @tf.function
    def eval_step(self, volume_batch, labels_batch):
        _, end_points = self.model(volume_batch, training=False)

        logits = end_points['Logits']
        preds = end_points['Predictions']

        loss = utils.cross_entropy_loss(logits, labels_batch)
        acc = utils.accuracy(logits, labels_batch)

        return loss, acc, preds

    def train_loop(self, train_list, metrics_dir):
        train_batches = utils.batcher(train_list, self.args['batch_size'])

        for coupled_batch in tqdm(train_batches):
            volume_batch, labels = self.process_data_into_to_dict_tf2(coupled_batch, is_training=True)
            self.train_step(volume_batch, labels)

        metrics = self.evaluate(train_list, ds='Train')
        utils.write_number_list(metrics[-1], join(metrics_dir, 'tr_true'), verbose=self.args['verbose'])
        return metrics

    def evaluate(self, coupled_list, ds='Val.'):
        coupled_batches = utils.batcher(coupled_list, self.args['batch_size'])

        loss_list, acc_list, preds_list, labels_list = [], [], [], []

        print('\nINFO: ++++++++++++++++++++ {} Evaluation ++++++++++++++++++++'.format(ds))
        for coupled_batch in tqdm(coupled_batches):
            volume_batch, labels = self.process_data_into_to_dict_tf2(coupled_batch)

            loss, acc, preds = self.eval_step(volume_batch, labels)

            loss_list.append(loss.numpy())
            acc_list.append(acc.numpy())
            preds_list.extend(preds.numpy())
            labels_list.extend(labels)

        mean_acc = np.mean(acc_list)
        mean_loss = np.mean(loss_list)
        auc_score = roc_auc_score(labels_list, preds_list)

        print('\n' + '=' * 34)
        print("||  INFO: {} Accuracy: {:.4f} ||".format(ds, mean_acc))
        print("||  INFO: {} Loss:     {:.4f} ||".format(ds, mean_loss))
        print("||  INFO: {} AUC:      {:.4f} ||".format(ds, auc_score))
        print('=' * 34)

        return mean_loss, mean_acc, auc_score, preds_list, labels_list

    def predict(self, inference_data):
        errors_map = defaultdict(int)
        volume_iterator = walk_np_files(inference_data) if self.args['preprocessed'] else walk_dicom_dirs(inference_data)

        for i, volume_path in enumerate(volume_iterator):
            if not self.args['preprocessed']:
                print('\nINFO: Preprocessing volume...')
                preprocessed, _ = preprocess(
                    volume_path,
                    errors_map,
                    self.args['num_slices'],
                    self.slice_size,
                    sample_volume=False,
                    verbose=self.args['verbose']
                )
            else:
                preprocessed = self.load_np_volume(volume_path)

            volume_batch = np.expand_dims(preprocessed, axis=0)
            volume_batch = utils.apply_window(volume_batch)

            _, end_points = self.model(volume_batch, training=False)
            preds = end_points['Predictions']

            print('\nINFO: Probability of cancer within 1 year: {:.5f}\n'.format(preds.numpy()[0][0]))

    def process_data_into_to_dict_tf2(self, coupled_batch, from_paths=True, is_training=False):
        volumes = []
        labels = []

        for volume, label in coupled_batch:
            try:
                if from_paths:
                    volume = self.load_np_volume(volume)

                crop_start = volume.shape[0] // 2 - self.args['num_slices'] // 2
                volume = volume[crop_start: crop_start + self.args['num_slices']]
                volumes.append(volume)

                if label is not None:
                    labels.append(label)
            except:
                print('\nERROR! Could not load:', volume)

        volumes = np.array(volumes)
        volume_batch = utils.apply_window(volumes)

        if labels:
            labels_np = np.array(labels).astype(np.int64)
        else:
            labels_np = np.zeros(volume_batch.shape[0], dtype=np.int64)

        return volume_batch, labels_np

    def load_np_volume(self, volume_file):
        if volume_file.endswith('.npz'):
            scan_arr = np.load(join(self.args['data_dir'], volume_file))['data']
        else:
            scan_arr = np.load(join(self.args['data_dir'], volume_file)).astype(np.float32)
        return scan_arr


def create_output_dirs(args):
    timestamp = date.today().strftime("%A_") + strftime("%H:%M:%S")
    out_dir_time = Path(str(args['out_dir']) + '_' + timestamp)
    save_dir = out_dir_time / 'models'
    metrics_dir = out_dir_time / 'metrics'
    val_preds_dir = metrics_dir / 'val_preds'
    tr_preds_dir = metrics_dir / 'tr_preds'
    plots_dir = out_dir_time / 'plots'

    for new_dir in out_dir_time, save_dir, val_preds_dir, tr_preds_dir, plots_dir:
        os.makedirs(new_dir, exist_ok=True)

    return save_dir, metrics_dir, plots_dir


def main(args):
    print('\nINFO: Initializing...')

    if args['device'] == 'GPU':
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args['gpu_id'])

    model = I3dForCTVolumes(args)

   
    pre_trained_ckpt = utils.load_pretrained_ckpt(args['ckpt'], args['data_dir'])
    model.model.load_weights(pre_trained_ckpt)

    if args['input']:
        print('\nINFO: Begin Inference \n')
        model.predict(args['input'])
    else:
        print('\nINFO: Begin Training')

        print('\nINFO: Hyperparams:')
        print('\n'.join([str(item) for item in args.items()]))

        save_dir, metrics_dir, plots_dir = create_output_dirs(args)

        train_list = utils.load_data_list(args['train'])
        val_list = utils.load_data_list(args['val'])
        val_labels = utils.get_list_labels(val_list)
        utils.write_number_list(val_labels, join(metrics_dir, 'val_true'), verbose=args['verbose'])

        metrics = defaultdict(list)
        for epoch in range(1, args['epochs'] + 1):
            print('\nINFO: +++++++++++++++++++++ EPOCH {} +++++++++++++++++++++'.format(epoch))
            start_time = time()
            shuffle(train_list)

            tr_epoch_metrics = model.train_loop(train_list, metrics_dir)

            print("\nINFO: Saving Weights...")
            model.model.save_weights("{}/epoch_{}/model".format(save_dir, epoch))  # ✅ FIX SAVE

            train_end_time = time()
            print('\nINFO: Train epoch duration: {:.2f} secs'.format(train_end_time - start_time))

            print("\nINFO: Begin Validation")
            val_metrics = model.evaluate(val_list)

            print('\nINFO: Val duration: {:.2f} secs'.format(time() - train_end_time))

            print('\nINFO: Writing metrics plotting them...')
            utils.write_metrics(metrics, tr_epoch_metrics, val_metrics, metrics_dir, epoch, verbose=args['verbose'])
            utils.plot_metrics(epoch, metrics_dir, plots_dir)


def train(**kwargs):
    final_kwargs = params()
    for key, value in kwargs.items():
        final_kwargs[key] = value
    main(final_kwargs)


def predict(**kwargs):
    final_kwargs = params()
    for key, value in kwargs.items():
        final_kwargs[key] = value
    main(final_kwargs)


def params():
    parser = argparse.ArgumentParser()

    default_out_dir = Path.home() / 'Lung-Cancer-Risk-Prediction' / 'out'
    default_data_dir = Path.home() / 'Lung-Cancer-Risk-Prediction' / 'data'
    lists_dir = default_data_dir / 'lists'

    parser.add_argument('--ckpt', default='cancer_fine_tuned', type=str)
    parser.add_argument('--num_slices', default=220, type=int)
    parser.add_argument('--verbose', default=False, type=bool)

    parser.add_argument('--epochs', default=40, type=int)
    parser.add_argument('--lr', default=0.0001, type=float)
    parser.add_argument('--keep_prob', default=0.8, type=float)
    parser.add_argument('--batch_size', default=2, type=int)
    parser.add_argument('--gpu_id', default=1, type=int)
    parser.add_argument('--device', default='GPU', type=str)

    parser.add_argument('--data_dir', default=default_data_dir)
    parser.add_argument('--train', default=lists_dir / 'train.list')
    parser.add_argument('--val', default=lists_dir / 'val.list')
    parser.add_argument('--out_dir', default=default_out_dir)

    parser.add_argument('--input', default=None, type=str)
    parser.add_argument('--preprocessed', default=False, type=bool)

    args, _ = parser.parse_known_args()
    return vars(args)


if __name__ == "__main__":
    kwargs = params()
    main(kwargs)