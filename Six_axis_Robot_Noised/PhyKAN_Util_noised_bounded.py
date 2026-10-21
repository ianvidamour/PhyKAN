#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from PhyKAN_Util_noised import PhyKAN as BasePhyKAN


class PhyKAN_inversebounded(BasePhyKAN):
    def __init__(self, *args, load_model=None, **kwargs):
        super().__init__(*args, load_model=load_model, **kwargs)
        if load_model!=None:
            for layer in self.load_model.filter_params:
                layer.requires_grad_(False)

    def forward_ik(self, Xin, discrete=False):
        return self.sig(self.forward(Xin, discrete=discrete)[-1])

    def train_ik(self, Xin, Yin, penalty=True, stability_penalty=True, lamda=1e-4, stablam=1e-5, discrete=False):
        self.filter_optim.zero_grad()
        self.threshold_optim.zero_grad()
        activations = self.forward(Xin, discrete=discrete)
        pred = self.sig(activations[-1])
        true_loc = self.load_model.forward(pred, input_sigmoid=False)[-1]
        loss_np = self.lossfn(true_loc, Xin)
        if penalty==True:
            penalty_loss = lamda * self.penalty(activations)
            loss = loss_np + penalty_loss
        else:
            loss = loss_np
        stability_loss = torch.tensor([0.0])
        if stability_penalty==True:
            loss.backward(retain_graph=True)
            stability_loss = 0
            if stability_penalty == True:
                for layer in self.filter_params:
                    params = torch.zeros_like(layer)
                    params[:,:,:,0] = 3*(layer[:,:,:,0]-0.5)
                    params[:,:,:,1:] = 10**(3.65+1.9*layer[:,:,:,1:])
                    gradients = layer.grad.abs().sum()
                    stability_loss = stability_loss+gradients*stablam
                loss = loss + stability_loss
        else:
            loss.backward()
        self.filter_optim.step()
        self.threshold_optim.step()
        return loss.item(), loss_np.item(), stability_loss.item()

    def train_ik_noised(self, Xin, Yin, penalty=True, stability_penalty=False, lamda=1e-4, stablam=1e-5, discrete=False, noise_k=0.01):
        self.filter_optim.zero_grad()
        self.threshold_optim.zero_grad()
        activations = self.forward(Xin, discrete=discrete)
        pred = self.sig(activations[-1])
        true_loc = self.noised_fw_kin(pred, noise_k)
        loss_np = self.lossfn(true_loc, Xin)
        if penalty==True:
            penalty_loss = lamda * self.penalty(activations)
            loss = loss_np + penalty_loss
        else:
            loss = loss_np
        stability_loss = torch.tensor([0.0])
        if stability_penalty==True:
            loss.backward(retain_graph=True)
            stability_loss = 0
            if stability_penalty == True:
                for layer in self.filter_params:
                    params = torch.zeros_like(layer)
                    params[:,:,:,0] = 3*(layer[:,:,:,0]-0.5)
                    params[:,:,:,1:] = 10**(3.65+1.9*layer[:,:,:,1:])
                    gradients = layer.grad.abs().sum()
                    stability_loss = stability_loss+gradients*stablam
                loss = loss + stability_loss
        else:
            loss.backward()
        self.filter_optim.step()
        self.threshold_optim.step()
        return loss.item(), loss_np.item(), stability_loss.item()
