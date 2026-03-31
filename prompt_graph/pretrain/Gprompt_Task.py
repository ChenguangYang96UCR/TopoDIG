import torch
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader
from prompt_graph.utils import Gprompt_link_loss
from prompt_graph.utils import edge_index_to_sparse_matrix, prepare_structured_data
from prompt_graph.data import load4link_prediction_single_graph,load4link_prediction_multi_graph
import time
from .base import PreTrain
import os

import ray 
from prompt_graph.data import load4node, load4graph, split_induced_graphs
from prompt_graph.utils import Gprompt_tuning_loss

from prompt_graph.tasker import NodeTask, GraphTask

import pickle
import random
import numpy as np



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




class GCL_Gprompt(PreTrain):
    def __init__(self, *args, **kwargs):    
        super().__init__(*args, **kwargs)
        self.dataloader = self.generate_loader_data()
        self.initialize_gnn(self.input_dim, self.hid_dim) 
        self.graph_pred_linear = torch.nn.Linear(self.hid_dim, self.output_dim).to(self.device)  

    def generate_loader_data(self):    
        if self.dataset_name in ['PubMed', 'CiteSeer', 'Cora', 'Computers', 'Photo','ogbn-arxiv', 'Flickr','Actor', 'Texas', 'Wisconsin', 'Cornell', 'Cora_Text']:            
            self.data, edge_label, edge_index, self.input_dim, self.output_dim, topo_edge_index = load4link_prediction_single_graph(self.dataset_name, self.is_tda, self.pos_thresh, self.neg_thresh)
            #print("*** self.data", vars(self.data))            
            print("*** edge_index from data loading: ", edge_index.shape)
            self.adj = edge_index_to_sparse_matrix(topo_edge_index, self.data.x.shape[0]).to(self.device)
            data = prepare_structured_data(self.data, topo_edge_index)
            if self.dataset_name in['ogbn-arxiv', 'Flickr']:
                return DataLoader(TensorDataset(data), batch_size = 1024, shuffle=True)
            else:
                return DataLoader(TensorDataset(data), batch_size=64, shuffle=True)
        
        elif self.dataset_name in ['MUTAG', 'ENZYMES', 'COLLAB', 'PROTEINS', 'IMDB-BINARY', 'REDDIT-BINARY', 'COX2', 'BZR', 'PTC_MR', 'ogbg-ppa', 'DD']:
            self.data, edge_label, edge_index, self.input_dim, self.output_dim = load4link_prediction_multi_graph(self.dataset_name,  self.is_tda, self.pos_thresh, self.neg_thresh)          
            self.adj = edge_index_to_sparse_matrix(self.data.topo_edge_index, self.data.x.shape[0]).to(self.device)
            data = prepare_structured_data(self.data, self.data.topo_edge_index)

            if self.dataset_name in  ['COLLAB', 'IMDB-BINARY', 'REDDIT-BINARY', 'ogbg-ppa', 'DD']:
                from torch_geometric import loader
                self.batch_dataloader = loader.DataLoader(self.data.to_data_list(),batch_size=256,shuffle=False)
                return DataLoader(TensorDataset(data), batch_size=5120000, shuffle=True)
            else:
                return DataLoader(TensorDataset(data), batch_size=64, shuffle=True)


    def pretrain(self):
        num_epoch = self.epochs
        train_loss_min = 1000000
        patience = 10
        cnt_wait = 0

        param_grid = {
        'learning_rate': 10 ** np.linspace(-3, -1, 1000),
        'weight_decay':  10 ** np.linspace(-5, -6, 1000)}
        params = {k: random.choice(v) for k, v in param_grid.items()}
        params['learning_rate'] = 0.020384933982524632
        params['weight_decay'] = 7.689283720758305e-06
        print(params)
        pre_train_model = 'GCL'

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
                          "acc_5_shot":  0, 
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
                            gnn_type = 'GCN', hid_dim = 128, prompt_type = 'Gprompt',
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





class GPPT_Gprompt(PreTrain):
    def __init__(self, *args, **kwargs):    
        super().__init__(*args, **kwargs)
        self.dataloader = self.generate_loader_data()
        self.initialize_gnn(self.input_dim, self.hid_dim) 
        self.graph_pred_linear = torch.nn.Linear(self.hid_dim, self.output_dim).to(self.device)  

    def generate_loader_data(self):    
        if self.dataset_name in ['PubMed', 'CiteSeer', 'Cora', 'Computers', 'Photo','ogbn-arxiv', 'Flickr','Actor', 'Texas', 'Wisconsin', 'Cornell', 'Cora_Text']:            
            self.data, edge_label, edge_index, self.input_dim, self.output_dim, topo_edge_index = load4link_prediction_single_graph(self.dataset_name, self.is_tda, self.pos_thresh, self.neg_thresh)
            #print("*** self.data", vars(self.data))            
            print("*** edge_index from data loading: ", edge_index.shape)
            self.adj = edge_index_to_sparse_matrix(topo_edge_index, self.data.x.shape[0]).to(self.device)
            data = prepare_structured_data(self.data, topo_edge_index)
            if self.dataset_name in['ogbn-arxiv', 'Flickr']:
                return DataLoader(TensorDataset(data), batch_size = 1024, shuffle=True)
            else:
                return DataLoader(TensorDataset(data), batch_size=64, shuffle=True)
        
        elif self.dataset_name in ['MUTAG', 'ENZYMES', 'COLLAB', 'PROTEINS', 'IMDB-BINARY', 'REDDIT-BINARY', 'COX2', 'BZR', 'PTC_MR', 'ogbg-ppa', 'DD']:
            self.data, edge_label, edge_index, self.input_dim, self.output_dim = load4link_prediction_multi_graph(self.dataset_name,  self.is_tda, self.pos_thresh, self.neg_thresh)          
            self.adj = edge_index_to_sparse_matrix(self.data.topo_edge_index, self.data.x.shape[0]).to(self.device)
            data = prepare_structured_data(self.data, self.data.topo_edge_index)

            if self.dataset_name in  ['COLLAB', 'IMDB-BINARY', 'REDDIT-BINARY', 'ogbg-ppa', 'DD']:
                from torch_geometric import loader
                self.batch_dataloader = loader.DataLoader(self.data.to_data_list(),batch_size=256,shuffle=False)
                return DataLoader(TensorDataset(data), batch_size=5120000, shuffle=True)
            else:
                return DataLoader(TensorDataset(data), batch_size=64, shuffle=True)


    def pretrain(self):
        num_epoch = self.epochs
        train_loss_min = 1000000
        patience = 10
        cnt_wait = 0

        param_grid = {
        'learning_rate': 10 ** np.linspace(-3, -1, 1000),
        'weight_decay':  10 ** np.linspace(-5, -6, 1000)}
        params = {k: random.choice(v) for k, v in param_grid.items()}
        params['learning_rate'] = 0.020384933982524632
        params['weight_decay'] = 7.689283720758305e-06
        print(params)
        pre_train_model = 'Edgepred_GPPT'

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
                          "acc_5_shot":  0, 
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
                            gnn_type = 'GCN', hid_dim = 128, prompt_type = 'Gprompt',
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
