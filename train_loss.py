import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from tools.cfg import py2cfg
import os
import torch
from torch import nn
import cv2
import numpy as np
import argparse
from pathlib import Path
from tools.metric import Evaluator
from pytorch_lightning.loggers import CSVLogger
import random
from tensorboardX import SummaryWriter
import scipy
from matplotlib import pyplot as plt



def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def get_args():
    parser = argparse.ArgumentParser()
    arg = parser.add_argument
    arg("-c", "--config_path", default=r'D:\MIEFNet-mainZ\MIEFNet-mainZ\config\synRS3D\Resnet18_Pyvig.py',type=Path, help="Path to the config.")
    return parser.parse_args()



class Supervision_Train(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.net = config.net

        self.loss = config.loss

        self.loss_path = config.loss_path
        self.writer = SummaryWriter(self.loss_path)
        self.losses = []
        self.val_losses = []

        self.metrics_train = Evaluator(num_class=config.num_classes)
        self.metrics_val = Evaluator(num_class=config.num_classes)

    def forward(self, x,y):
        # only net is used in the prediction/inference
        seg_pre = self.net(x,y)
        return seg_pre

    def append_loss(self, loss, val_loss):
        if not os.path.exists(self.loss_path):
            os.makedirs(self.loss_path)

        if loss is not None:
            self.losses.append(loss.detach().cpu().numpy())
            with open(os.path.join(self.loss_path, "epoch_loss.txt"), 'a') as f:
                f.write(f"{len(self.losses)}: {loss.detach().cpu().numpy()}\n")
            self.writer.add_scalar('loss', loss, len(self.losses))

        if val_loss is not None:
            self.val_losses.append(val_loss.detach().cpu().numpy())
            with open(os.path.join(self.loss_path, "epoch_val_loss.txt"), 'a') as f:
                f.write(f"{len(self.val_losses)}: {val_loss.detach().cpu().numpy()}\n")
            self.writer.add_scalar('val_loss', val_loss, len(self.val_losses))

        self.loss_plot()




    def loss_plot(self):
        iters = range(len(self.losses))

        self.losses = [lo for lo in self.losses]
        self.val_losses = [vl for vl in self.val_losses]

        print(f"iters length: {len(iters)}")
        print(f"train loss length: {len(self.losses)}")
        print(f"val loss length: {len(self.val_losses)}")

        plt.figure()
        plt.plot(iters, self.losses, 'red', linewidth=2, label='train loss')
        plt.plot(iters, self.val_losses, 'coral', linewidth=2, label='val loss')
        try:
            if len(self.losses) < 25:
                num = 5
            else:
                num = 15

            plt.plot(iters, scipy.signal.savgol_filter(self.losses, num, 3), 'green', linestyle='--', linewidth=2,
                     label='smooth train loss')
            plt.plot(iters, scipy.signal.savgol_filter(self.val_losses, num, 3), '#8B4513', linestyle='--', linewidth=2,
                     label='smooth val loss')
        except:
            pass

        plt.grid(True)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend(loc="upper right")

        plt.savefig(os.path.join(self.loss_path, "epoch_loss.png"))

        plt.cla()
        plt.close("all")

    def training_step(self, batch, batch_idx):
        img, dsm, mask = batch['img'],batch['dsm'], batch['gt_semantic_seg']

        prediction = self.net(img,dsm)
        # print(f"prediction shape: {prediction.shape}")

        loss = self.loss(prediction, mask)
        self.loss1 = loss


        if self.config.use_aux_loss:
            pre_mask = nn.Softmax(dim=1)(prediction)
            # print(f"argmax before:{pre_mask.shape}")
            pre_mask = pre_mask.argmax(dim=1)
            # print(f"argmax after:{pre_mask.shape}")

        else:
            pre_mask = nn.Softmax(dim=1)(prediction)

        for i in range(mask.shape[0]):
            self.metrics_train.add_batch(mask[i].cpu().numpy(), pre_mask[i].cpu().numpy())
        # print("loss:",loss)

        return {"loss": loss}

    def on_train_epoch_end(self):
        if 'vaihingen' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_train.Intersection_over_Union()[:-1]) * 100
            F1 = np.nanmean(self.metrics_train.F1()[:-1]) * 100
        elif 'potsdam' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_train.Intersection_over_Union()[:-1]) * 100
            F1 = np.nanmean(self.metrics_train.F1()[:-1]) * 100
        elif 'synRS3D' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_train.Intersection_over_Union()[:-1]) * 100
            F1 = np.nanmean(self.metrics_train.F1()[:-1]) * 100
        elif 'whubuilding' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_train.Intersection_over_Union()[:-1]) * 100
            F1 = np.nanmean(self.metrics_train.F1()[:-1]) * 100
        elif 'massbuilding' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_train.Intersection_over_Union()[:-1]) * 100
            F1 = np.nanmean(self.metrics_train.F1()[:-1]) * 100
        elif 'cropland' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_train.Intersection_over_Union()[:-1]) * 100
            F1 = np.nanmean(self.metrics_train.F1()[:-1]) * 100
        else:
            mIoU = np.nanmean(self.metrics_train.Intersection_over_Union()) * 100
            F1 = np.nanmean(self.metrics_train.F1()) * 100

        OA = np.nanmean(self.metrics_train.OA()) * 100
        iou_per_class = self.metrics_train.Intersection_over_Union() * 100
        eval_value = {'mIoU': mIoU,
                      'F1': F1,
                      'OA': OA}
        print('train:', eval_value)

        iou_value = {}
        for class_name, iou in zip(self.config.classes, iou_per_class):
            iou_value[class_name] = iou
        print(iou_value)
        self.metrics_train.reset()
        log_dict = {'train_mIoU': mIoU, 'train_F1': F1, 'train_OA': OA}
        self.log_dict(log_dict, prog_bar=True)
        self.append_loss(self.loss1,self.loss2)

    def validation_step(self, batch, batch_idx):
        img, dsm, mask = batch['img'],batch['dsm'],batch['gt_semantic_seg']
        prediction = self.forward(img, dsm)
        pre_mask = nn.Softmax(dim=1)(prediction)
        pre_mask = pre_mask.argmax(dim=1)
        for i in range(mask.shape[0]):
            self.metrics_val.add_batch(mask[i].cpu().numpy(), pre_mask[i].cpu().numpy())

        loss_val = self.loss(prediction, mask)
        # self.append_loss2(loss_val)
        self.loss2 = loss_val

        # print("loss_val:", loss_val)
        return {"loss_val": loss_val}

    def on_validation_epoch_end(self):
        if 'vaihingen' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_val.Intersection_over_Union()[:-1]) * 100
            F1 = np.nanmean(self.metrics_val.F1()[:-1]) * 100
        elif 'potsdam' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_val.Intersection_over_Union()[:-1]) * 100
            F1 = np.nanmean(self.metrics_val.F1()[:-1]) * 100
        elif 'synRS3D' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_train.Intersection_over_Union()[:-1]) * 100
            F1 = np.nanmean(self.metrics_train.F1()[:-1]) * 100
        elif 'whubuilding' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_val.Intersection_over_Union()[:-1]) * 100
            F1 = np.nanmean(self.metrics_val.F1()[:-1]) * 100
        elif 'massbuilding' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_val.Intersection_over_Union()[:-1]) * 100
            F1 = np.nanmean(self.metrics_val.F1()[:-1]) * 100
        elif 'cropland' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_val.Intersection_over_Union()[:-1]) * 100
            F1 = np.nanmean(self.metrics_val.F1()[:-1]) * 100
        else:
            mIoU = np.nanmean(self.metrics_val.Intersection_over_Union()) * 100
            F1 = np.nanmean(self.metrics_val.F1()) * 100

        OA = np.nanmean(self.metrics_val.OA()) * 100
        iou_per_class = self.metrics_val.Intersection_over_Union()

        eval_value = {'mIoU': mIoU,
                      'F1': F1,
                      'OA': OA}
        print('val:', eval_value)
        iou_value = {}
        for class_name, iou in zip(self.config.classes, iou_per_class):
            iou_value[class_name] = iou * 100
        print(iou_value)

        self.metrics_val.reset()
        log_dict = {'val_mIoU': mIoU, 'val_F1': F1, 'val_OA': OA}
        self.log_dict(log_dict, prog_bar=True)

    def configure_optimizers(self):
        optimizer = self.config.optimizer
        lr_scheduler = self.config.lr_scheduler

        return [optimizer], [lr_scheduler]

    def train_dataloader(self):

        return self.config.train_loader

    def val_dataloader(self):

        return self.config.val_loader


# training
def main():
    args = get_args()
    config = py2cfg(args.config_path)
    seed_everything(42)

    checkpoint_callback = ModelCheckpoint(save_top_k=config.save_top_k, monitor=config.monitor,
                                          save_last=config.save_last, mode=config.monitor_mode,
                                          dirpath=config.weights_path,
                                          filename=config.weights_name)
    logger = CSVLogger('lightning_logs', name=config.log_name)

    model = Supervision_Train(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    # input_data = input_data.to(device)
    if config.pretrained_ckpt_path:
        model = Supervision_Train.load_from_checkpoint(config.pretrained_ckpt_path, config=config)

    trainer = pl.Trainer(devices=config.gpus, max_epochs=config.max_epoch, accelerator='auto',
                         check_val_every_n_epoch=config.check_val_every_n_epoch,
                         callbacks=[checkpoint_callback], strategy='auto',
                         logger=logger)

    trainer.fit(model=model, ckpt_path=config.resume_ckpt_path)


if __name__ == "__main__":
   main()

