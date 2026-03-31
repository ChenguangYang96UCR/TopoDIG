import torch
import torch.optim as optim
from torch.autograd import Variable
from torch_geometric.loader import DataLoader
from torch.utils.data import TensorDataset
from prompt_graph.data import load4link_prediction_multi_graph, load4link_prediction_single_graph
from torch.optim import Adam
import time
from .base import PreTrain
import os

from prompt_graph.model import GAT, GCN, GCov, GIN, GraphSAGE, GraphTransformer
from prompt_graph.data import load4link_prediction_single_graph,load4link_prediction_multi_graph


import ray 
from prompt_graph.prompt import GPF, GPF_plus, LightPrompt,HeavyPrompt, Gprompt, GPPTPrompt, DiffPoolPrompt, SAGPoolPrompt
from prompt_graph.prompt import featureprompt, downprompt
from torch import nn, optim
from prompt_graph.data import load4node, load4graph
from prompt_graph.utils import Gprompt_tuning_loss

from prompt_graph.tasker import NodeTask, GraphTask
from prompt_graph.utils import seed_everything
#from torchsummary import summary
from prompt_graph.utils import print_model_parameters
from prompt_graph.utils import  get_args
from prompt_graph.data import load4node,load4graph, split_induced_graphs
import pickle
import random
import numpy as np
import pandas as pd




class Gprompt_GPPT_Task(PreTrain):
    def __init__(self, *args, **kwargs):    
        super().__init__(*args, **kwargs)  
        self.dataloader = self.generate_loader_data()
        self.initialize_gnn(self.input_dim, self.hid_dim) 
        self.graph_pred_linear = torch.nn.Linear(self.hid_dim, self.output_dim).to(self.device)  

    def generate_loader_data(self):
        if self.dataset_name in ['PubMed', 'CiteSeer', 'Cora', 'Computers', 'Photo','ogbn-arxiv', 'Flickr', 'Actor', 'Texas', 'Wisconsin', 'Cornell', 'Cora_Text']:
            self.data, edge_label, edge_index, self.input_dim, self.output_dim, self.topo_edge_index = load4link_prediction_single_graph(self.dataset_name, self.is_tda, self.pos_thresh, self.neg_thresh)  
            self.data.to(self.device) 
            self.topo_edge_index = self.topo_edge_index.to(self.device)
            
            edge_index = edge_index.transpose(0, 1)
            print("** edge_label: {}, edge_index: {}".format(edge_label.shape, edge_index.shape))
            
            data = TensorDataset(edge_label, edge_index)
            if self.dataset_name in['ogbn-arxiv', 'Flickr']:
                return DataLoader(data, batch_size = 1024, shuffle=True)
            else:
                return DataLoader(data, batch_size=64, shuffle=True)
        
        elif self.dataset_name in ['MUTAG', 'ENZYMES', 'COLLAB', 'PROTEINS', 'IMDB-BINARY', 'REDDIT-BINARY', 'COX2', 'BZR', 'PTC_MR', 'ogbg-ppa', 'DD']:
            self.data, edge_label, edge_index, self.input_dim, self.output_dim = load4link_prediction_multi_graph(self.dataset_name)
            self.data.to(self.device)
            edge_index = edge_index.transpose(0, 1)
            data = TensorDataset(edge_label, edge_index)
            #print(data[0]) 
            if self.dataset_name in ['COLLAB', 'IMDB-BINARY', 'REDDIT-BINARY', 'ogbg-ppa', 'DD']:
                self.batch_dataloader = DataLoader(self.data.to_data_list(),batch_size=256,shuffle=False)
                return DataLoader(data, batch_size=512000, shuffle=True)

            return DataLoader(data, batch_size=64, shuffle=True)
      
    def pretrain_one_epoch(self):

        accum_loss, total_step = 0, 0
        device = self.device

        criterion = torch.nn.BCEWithLogitsLoss()
        
        self.gnn.train()
        for step, (batch_edge_label, batch_edge_index) in enumerate(self.dataloader):
            self.optimizer.zero_grad()

            batch_edge_label = batch_edge_label.to(device)
            batch_edge_index = batch_edge_index.to(device)
            if self.dataset_name in ['COLLAB', 'IMDB-BINARY', 'REDDIT-BINARY', 'ogbg-ppa', 'DD']:
                for batch_id, batch_graph in enumerate(self.batch_dataloader):
                    batch_graph.to(device)
                    if(batch_id==0):
                        out = self.gnn(batch_graph.x, batch_graph.edge_index)
                    else:
                        out = torch.concatenate([out, self.gnn(batch_graph.x, batch_graph.edge_index)],dim=0)
            else:
                #out = self.gnn(self.data.x, self.data.edge_index)
                out = self.gnn(self.data.x, self.topo_edge_index)
            
            node_emb = self.graph_pred_linear(out)
          
            batch_edge_index = batch_edge_index.transpose(0,1)
            batch_pred_log = self.gnn.decode(node_emb,batch_edge_index).view(-1)
            loss = criterion(batch_pred_log, batch_edge_label)

            loss.backward()
            self.optimizer.step()

            accum_loss += float(loss.detach().cpu().item())
            total_step += 1
            
        return accum_loss / total_step





    def pretrain(self):
        num_epoch = self.epochs
        train_loss_min = 1000000
        patience = 10
        cnt_wait = 0

        param_grid = {
        'learning_rate': 10 ** np.linspace(-3, -1, 1000),
        'weight_decay':  10 ** np.linspace(-5, -6, 1000)}
        params = {k: random.choice(v) for k, v in param_grid.items()}
        params['learning_rate'] =  0.020384933982524632
        params['weight_decay'] = 7.689283720758305e-06

        pre_train_model = "Edgepred_Gprompt"  # 'Edgepre_GPPT'
        if self.is_tda:
            folder = "/home/pliang/GraphPrompt/ProG_landmark_test/Experiment/pre_py_tda/{}".format(self.dataset_name)
            if not os.path.exists(folder):
                os.makedirs(folder)
            pre_train_model_path = folder + "/{}.{}.{}.{}.{}_{}.pth".format(pre_train_model, self.gnn_type, str(self.hid_dim) + 'hidden_dim', str(self.learning_rate) + 'lr', self.pos_thresh, self.neg_thresh)
        else:
            folder = "/home/pliang/GraphPrompt/ProG_landmark_test/Experiment/pre_py/{}".format(self.dataset_name)
            if not os.path.exists(folder):
                os.makedirs(folder)
            pre_train_model_path = folder + "/{}.{}.{}.{}.pth".format(pre_train_model, self.gnn_type, str(self.hid_dim) + 'hidden_dim', str(self.learning_rate) + 'lr')

        data, input_dim, output_dim = load4node(self.dataset_name)   
        data = data.to(self.device)
        graphs_list = None
        print("++++  pre_train_model_path exists? ", os.path.exists(pre_train_model_path))
        
        
        k_shot_acc = []
        k_shot_std = []
        for shot_num in [1, 5, 10]:
            tasker = NodeTask(pre_train_model_path = pre_train_model_path, 
                        dataset_name = self.dataset_name, num_layer = 2,
                        gnn_type = 'GCN', hid_dim = 128, prompt_type = 'GPPT',
                        epochs = self.epochs, shot_num = shot_num, device=self.device, lr = params['learning_rate'], wd = params['weight_decay'],
                        batch_size = 32, data = data, input_dim = input_dim, output_dim = output_dim, graphs_list = graphs_list)
            avg_best_loss, mean_test_acc, std_test_acc, mean_f1, std_f1, mean_roc, std_roc, _, _= tasker.run()
            k_shot_acc.append(round(mean_test_acc*100, 2))
            k_shot_std.append(round(std_test_acc*100, 2))
        print("lr: {}, pos_thresh: {}, neg_thresh: {}".format(self.learning_rate, self.pos_thresh, self.neg_thresh), k_shot_acc, k_shot_std)

        ray.train.report({"acc_1_shot":  k_shot_acc[0], 
                          "acc_5_shot":  k_shot_acc[1], 
                          "acc_10_shot": k_shot_acc[2], 
                          "std_1_shot":  k_shot_std[0], 
                          "std_5_shot":  k_shot_std[1], 
                          "std_10_shot": k_shot_std[2],})


class GCL_GPPT(PreTrain):
    def __init__(self, *args, **kwargs):    
        super().__init__(*args, **kwargs)  
        self.dataloader = self.generate_loader_data()
        self.initialize_gnn(self.input_dim, self.hid_dim) 
        self.graph_pred_linear = torch.nn.Linear(self.hid_dim, self.output_dim).to(self.device)  

    def generate_loader_data(self):
        if self.dataset_name in ['PubMed', 'CiteSeer', 'Cora', 'Computers', 'Photo','ogbn-arxiv', 'Flickr', 'Actor', 'Texas', 'Wisconsin', 'Cornell', 'Cora_Text']:
            self.data, edge_label, edge_index, self.input_dim, self.output_dim, self.topo_edge_index = load4link_prediction_single_graph(self.dataset_name, self.is_tda, self.pos_thresh, self.neg_thresh)  
            self.data.to(self.device) 
            self.topo_edge_index = self.topo_edge_index.to(self.device)
            
            edge_index = edge_index.transpose(0, 1)
            print("** edge_label: {}, edge_index: {}".format(edge_label.shape, edge_index.shape))
            
            data = TensorDataset(edge_label, edge_index)
            if self.dataset_name in['ogbn-arxiv', 'Flickr']:
                return DataLoader(data, batch_size = 1024, shuffle=True)
            else:
                return DataLoader(data, batch_size=64, shuffle=True)
        
        elif self.dataset_name in ['MUTAG', 'ENZYMES', 'COLLAB', 'PROTEINS', 'IMDB-BINARY', 'REDDIT-BINARY', 'COX2', 'BZR', 'PTC_MR', 'ogbg-ppa', 'DD']:
            self.data, edge_label, edge_index, self.input_dim, self.output_dim = load4link_prediction_multi_graph(self.dataset_name)
            self.data.to(self.device)
            edge_index = edge_index.transpose(0, 1)
            data = TensorDataset(edge_label, edge_index)
            #print(data[0]) 
            if self.dataset_name in ['COLLAB', 'IMDB-BINARY', 'REDDIT-BINARY', 'ogbg-ppa', 'DD']:
                self.batch_dataloader = DataLoader(self.data.to_data_list(),batch_size=256,shuffle=False)
                return DataLoader(data, batch_size=512000, shuffle=True)

            return DataLoader(data, batch_size=64, shuffle=True)
      
    def pretrain_one_epoch(self):
        accum_loss, total_step = 0, 0
        device = self.device

        criterion = torch.nn.BCEWithLogitsLoss()
        
        self.gnn.train()
        for step, (batch_edge_label, batch_edge_index) in enumerate(self.dataloader):
            self.optimizer.zero_grad()

            batch_edge_label = batch_edge_label.to(device)
            batch_edge_index = batch_edge_index.to(device)
            if self.dataset_name in ['COLLAB', 'IMDB-BINARY', 'REDDIT-BINARY', 'ogbg-ppa', 'DD']:
                for batch_id, batch_graph in enumerate(self.batch_dataloader):
                    batch_graph.to(device)
                    if(batch_id==0):
                        out = self.gnn(batch_graph.x, batch_graph.edge_index)
                    else:
                        out = torch.concatenate([out, self.gnn(batch_graph.x, batch_graph.edge_index)],dim=0)
            else:
                #out = self.gnn(self.data.x, self.data.edge_index)
                out = self.gnn(self.data.x, self.topo_edge_index)
            
            node_emb = self.graph_pred_linear(out)
          
            batch_edge_index = batch_edge_index.transpose(0,1)
            batch_pred_log = self.gnn.decode(node_emb,batch_edge_index).view(-1)
            loss = criterion(batch_pred_log, batch_edge_label)

            loss.backward()
            self.optimizer.step()

            accum_loss += float(loss.detach().cpu().item())
            total_step += 1
            
        return accum_loss / total_step





    def pretrain(self):
        num_epoch = self.epochs
        train_loss_min = 1000000
        patience = 10
        cnt_wait = 0

        param_grid = {
        'learning_rate': 10 ** np.linspace(-3, -1, 1000),
        'weight_decay':  10 ** np.linspace(-5, -6, 1000)}
        params = {k: random.choice(v) for k, v in param_grid.items()}
        params['learning_rate'] =  0.020384933982524632
        params['weight_decay'] = 7.689283720758305e-06

        pre_train_model = "GCL"  # 'Edgepre_GPPT'
        if self.is_tda:
            folder = "/home/pliang/GraphPrompt/ProG_landmark_test/Experiment/pre_py_tda/{}".format(self.dataset_name)
            if not os.path.exists(folder):
                os.makedirs(folder)
            pre_train_model_path = folder + "/{}.{}.{}.{}.{}_{}.pth".format(pre_train_model, self.gnn_type, str(self.hid_dim) + 'hidden_dim', str(self.learning_rate) + 'lr', self.pos_thresh, self.neg_thresh)
        else:
            folder = "/home/pliang/GraphPrompt/ProG_landmark_test/Experiment/pre_py/{}".format(self.dataset_name)
            if not os.path.exists(folder):
                os.makedirs(folder)
            pre_train_model_path = folder + "/{}.{}.{}.{}.pth".format(pre_train_model, self.gnn_type, str(self.hid_dim) + 'hidden_dim', str(self.learning_rate) + 'lr')

        data, input_dim, output_dim = load4node(self.dataset_name)   
        data = data.to(self.device)
        graphs_list = None
        print("++++  pre_train_model_path exists? ", os.path.exists(pre_train_model_path))
        
        
        k_shot_acc = []
        k_shot_std = []
        for shot_num in [1, 5, 10]:
            tasker = NodeTask(pre_train_model_path = pre_train_model_path, 
                        dataset_name = self.dataset_name, num_layer = 2,
                        gnn_type = 'GCN', hid_dim = 128, prompt_type = 'GPPT',
                        epochs = self.epochs, shot_num = shot_num, device=self.device, lr = params['learning_rate'], wd = params['weight_decay'],
                        batch_size = 32, data = data, input_dim = input_dim, output_dim = output_dim, graphs_list = graphs_list)
            avg_best_loss, mean_test_acc, std_test_acc, mean_f1, std_f1, mean_roc, std_roc, _, _= tasker.run()
            k_shot_acc.append(round(mean_test_acc*100, 2))
            k_shot_std.append(round(std_test_acc*100, 2))
        print("lr: {}, pos_thresh: {}, neg_thresh: {}".format(self.learning_rate, self.pos_thresh, self.neg_thresh), k_shot_acc, k_shot_std)

        ray.train.report({"acc_1_shot":  k_shot_acc[0], 
                          "acc_5_shot":  k_shot_acc[1], 
                          "acc_10_shot": k_shot_acc[2], 
                          "std_1_shot":  k_shot_std[0], 
                          "std_5_shot":  k_shot_std[1], 
                          "std_10_shot": k_shot_std[2],})



