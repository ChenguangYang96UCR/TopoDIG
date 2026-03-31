import torch
from torch.autograd import Variable
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data
from random import shuffle
import random
from prompt_graph.utils import mkdir, graph_views
from prompt_graph.data import load4node, load4graph, NodePretrain, split_induced_graphs
from torch.optim import Adam
import os
from.base import PreTrain

import ray 
import pickle
import random
import numpy as np
import copy
from prompt_graph.tasker import NodeTask

def load_induced_graph(dataset_name, data, device):

    folder_path = '/home/pliang/GraphPrompt/ProG_landmark_test/Experiment/induced_graph/' + dataset_name
    if not os.path.exists(folder_path):
            os.makedirs(folder_path)

    file_path = folder_path + '/induced_graph_min100_max300.pkl'
    if os.path.exists(file_path):
            with open(file_path, 'rb') as f:
                print('loading induced graph...')
                graphs_list = pickle.load(f)
                print('Done!!!')
    else:
        print('Begin split_induced_graphs.')
        split_induced_graphs(data, folder_path, device, smallest_size=100, largest_size=300)
        with open(file_path, 'rb') as f:
            graphs_list = pickle.load(f)
    graphs_list = [graph.to(device) for graph in graphs_list]
    return graphs_list


class Gprompt_All_in_One(PreTrain):
    def __init__(self, *args, **kwargs):    # hid_dim=16
        super().__init__(*args, **kwargs)
        self.load_graph_data()
        self.initialize_gnn(self.input_dim, self.hid_dim)   
        self.projection_head = torch.nn.Sequential(torch.nn.Linear(self.hid_dim, self.hid_dim),
                                                   torch.nn.ReLU(inplace=True),
                                                   torch.nn.Linear(self.hid_dim, self.hid_dim)).to(self.device)
    def load_graph_data(self):

        if self.dataset_name in ['PubMed', 'CiteSeer', 'Cora','Computers', 'Photo', 'Reddit', 'WikiCS', 'Flickr', 'ogbn-arxiv','Actor', 'Texas', 'Wisconsin', 'Cornell', 'Cora_Text']:
            self.graph_list, self.input_dim, self.topo_edge_index = NodePretrain(dataname = self.dataset_name, num_parts=200, is_tda=self.is_tda, pos_thresh=self.pos_thresh, neg_thresh=self.neg_thresh)
           
        else:
            self.input_dim, self.out_dim, self.graph_list= load4graph(self.dataset_name,pretrained=True)

    def pretrain(self, batch_size=10, aug1='dropN', aug2="permE", aug_ratio=None, lr=0.01, decay=0.0001, epochs=100):
        self.to(self.device)

        param_grid = {
        'learning_rate': 10 ** np.linspace(-3, -1, 1000),
        'weight_decay':  10 ** np.linspace(-5, -6, 1000)}
        params = {k: random.choice(v) for k, v in param_grid.items()}
        params['learning_rate'] =  0.020384933982524632
        params['weight_decay'] = 7.689283720758305e-06

        #if self.dataset_name == 'CiteSeer' or self.dataset_name == 'Cora':
        #    params['learning_rate'] =  0.03307649780744241
        #    params['weight_decay'] = 5.232614239486667e-06

        pre_train_model = 'Edgepred_Gprompt' #'GCL'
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
        graphs_list = load_induced_graph(self.dataset_name, data, self.device) 

        if not os.path.exists(pre_train_model_path):
            ray.train.report({"acc_1_shot": 0, 
                  "acc_5_shot": 0, 
                  "acc_10_shot": 0,
                  "std_1_shot":  0, 
                  "std_5_shot":  0, 
                  "std_10_shot": 0})
            return
   
        k_shot_acc = []
        k_shot_std = []
        for shot_num in [1, 5, 10]:
            tasker = NodeTask(pre_train_model_path = pre_train_model_path, 
                            dataset_name = self.dataset_name, num_layer = 2,
                            gnn_type = 'GCN', hid_dim = 128, prompt_type = 'All-in-one',
                            epochs = self.epochs, shot_num = shot_num, device=self.device, lr = params['learning_rate'], wd = params['weight_decay'],
                            batch_size = 32, data = data, input_dim = input_dim, output_dim = output_dim, graphs_list = graphs_list)
            avg_best_loss, mean_test_acc, std_test_acc, mean_f1, std_f1, mean_roc, std_roc, _, _= tasker.run()
            k_shot_acc.append(round(mean_test_acc*100, 2))
            k_shot_std.append(round(std_test_acc*100, 2))
        print("lr: {}, pos_thresh: {}, neg_thresh: {}".format(self.learning_rate, self.pos_thresh, self.neg_thresh), k_shot_acc, k_shot_std)

        ray.train.report({"acc_1_shot": k_shot_acc[0], 
                          "acc_5_shot": k_shot_acc[1], 
                          "acc_10_shot": k_shot_acc[2],
                          "std_1_shot":  k_shot_std[0], 
                          "std_5_shot":  k_shot_std[1], 
                          "std_10_shot": k_shot_std[2]})
        


class GPPT_All_in_One(PreTrain):
    def __init__(self, *args, **kwargs):    # hid_dim=16
        super().__init__(*args, **kwargs)
        self.load_graph_data()
        self.initialize_gnn(self.input_dim, self.hid_dim)   
        self.projection_head = torch.nn.Sequential(torch.nn.Linear(self.hid_dim, self.hid_dim),
                                                   torch.nn.ReLU(inplace=True),
                                                   torch.nn.Linear(self.hid_dim, self.hid_dim)).to(self.device)
    def load_graph_data(self):

        if self.dataset_name in ['PubMed', 'CiteSeer', 'Cora','Computers', 'Photo', 'Reddit', 'WikiCS', 'Flickr', 'ogbn-arxiv','Actor', 'Texas', 'Wisconsin','Cornell', 'Cora_Text']:
            self.graph_list, self.input_dim, self.topo_edge_index = NodePretrain(dataname = self.dataset_name, num_parts=200, is_tda=self.is_tda, pos_thresh=self.pos_thresh, neg_thresh=self.neg_thresh)
           
        else:
            self.input_dim, self.out_dim, self.graph_list= load4graph(self.dataset_name,pretrained=True)

    def pretrain(self, batch_size=10, aug1='dropN', aug2="permE", aug_ratio=None, lr=0.01, decay=0.0001, epochs=100):
        self.to(self.device)

        param_grid = {
        'learning_rate': 10 ** np.linspace(-3, -1, 1000),
        'weight_decay':  10 ** np.linspace(-5, -6, 1000)}
        params = {k: random.choice(v) for k, v in param_grid.items()}
        params['learning_rate'] =  0.020384933982524632
        params['weight_decay'] = 7.689283720758305e-06

        #if self.dataset_name == 'CiteSeer' or self.dataset_name == 'Cora':
        #    params['learning_rate'] =  0.03307649780744241
        #    params['weight_decay'] = 5.232614239486667e-06

        pre_train_model = 'Edgepred_GPPT' #'GCL'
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
        graphs_list = load_induced_graph(self.dataset_name, data, self.device) 

        if not os.path.exists(pre_train_model_path):
            ray.train.report({"acc_1_shot": 0, 
                  "acc_5_shot": 0, 
                  "acc_10_shot": 0,
                  "std_1_shot":  0, 
                  "std_5_shot":  0, 
                  "std_10_shot": 0})
            return
   
        k_shot_acc = []
        k_shot_std = []
        for shot_num in [1, 5, 10]:
            tasker = NodeTask(pre_train_model_path = pre_train_model_path, 
                            dataset_name = self.dataset_name, num_layer = 2,
                            gnn_type = 'GCN', hid_dim = 128, prompt_type = 'All-in-one',
                            epochs = self.epochs, shot_num = shot_num, device=self.device, lr = params['learning_rate'], wd = params['weight_decay'],
                            batch_size = 32, data = data, input_dim = input_dim, output_dim = output_dim, graphs_list = graphs_list)
            avg_best_loss, mean_test_acc, std_test_acc, mean_f1, std_f1, mean_roc, std_roc, _, _= tasker.run()
            k_shot_acc.append(round(mean_test_acc*100, 2))
            k_shot_std.append(round(std_test_acc*100, 2))
        print("lr: {}, pos_thresh: {}, neg_thresh: {}".format(self.learning_rate, self.pos_thresh, self.neg_thresh), k_shot_acc, k_shot_std)

        ray.train.report({"acc_1_shot": k_shot_acc[0], 
                          "acc_5_shot": k_shot_acc[1], 
                          "acc_10_shot": k_shot_acc[2],
                          "std_1_shot":  k_shot_std[0], 
                          "std_5_shot":  k_shot_std[1], 
                          "std_10_shot": k_shot_std[2]})