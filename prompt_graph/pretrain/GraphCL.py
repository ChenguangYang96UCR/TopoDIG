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

class GraphCL(PreTrain):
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
    
    def get_loader(self, graph_list, batch_size,aug1=None, aug2=None, aug_ratio=None):
        print("***** len graph_list: ", len(graph_list))

        if len(graph_list) % batch_size == 1:
            raise KeyError(
                "batch_size {} makes the last batch only contain 1 graph, \n which will trigger a zero bug in GraphCL!")
        
        shuffle(graph_list)
        if aug1 is None:
            aug1 = random.sample(['dropN', 'permE', 'maskN'], k=1)
        if aug2 is None:
            aug2 = random.sample(['dropN', 'permE', 'maskN'], k=1)
        if aug_ratio is None:
            aug_ratio = random.randint(1, 3) * 1.0 / 10  # 0.1,0.2,0.3

        print("===graph views: {} and {} with aug_ratio: {}".format(aug1, aug2, aug_ratio))

        view_list_1 = []
        view_list_2 = []
        for g in graph_list:
            view_g = graph_views(data=g, aug=aug1, aug_ratio=aug_ratio)
            view_g = Data(x=view_g.x, edge_index=view_g.edge_index)
            view_list_1.append(view_g)
            view_g = graph_views(data=g, aug=aug2, aug_ratio=aug_ratio)
            view_g = Data(x=view_g.x, edge_index=view_g.edge_index)
            view_list_2.append(view_g)
        
        if self.dataset_name in ["Texas", 'Cornell']:
            batch_size = len(graph_list)

        loader1 = DataLoader(view_list_1, batch_size=batch_size, shuffle=False,
                                num_workers=1)  # you must set shuffle=False !
        loader2 = DataLoader(view_list_2, batch_size=batch_size, shuffle=False,
                                num_workers=1)  # you must set shuffle=False !

        return loader1, loader2
    
    def forward_cl(self, x, edge_index, batch):
        x = self.gnn(x, edge_index, batch)
        x = self.projection_head(x)
        return x

    def loss_cl(self, x1, x2):
        T = 0.1
        batch_size, _ = x1.size()
        x1_abs = x1.norm(dim=1)
        x2_abs = x2.norm(dim=1)
        sim_matrix = torch.einsum('ik,jk->ij', x1, x2) / torch.einsum('i,j->ij', x1_abs, x2_abs)
        sim_matrix = torch.exp(sim_matrix / T)
        pos_sim = sim_matrix[range(batch_size), range(batch_size)]
        loss = - torch.log(pos_sim / (sim_matrix.sum(dim=1) + 1e-4)).mean()
        # loss = pos_sim / ((sim_matrix.sum(dim=1) - pos_sim) + 1e-4)
        # loss = - torch.log(loss).mean() 
        return loss

    def train_graphcl(self, loader1, loader2, optimizer):
        self.train()
        train_loss_accum = 0
        total_step = 0
        for step, batch in enumerate(zip(loader1, loader2)):
            batch1, batch2 = batch
            optimizer.zero_grad()
            x1 = self.forward_cl(batch1.x.to(self.device), batch1.edge_index.to(self.device), batch1.batch.to(self.device))
            x2 = self.forward_cl(batch2.x.to(self.device), batch2.edge_index.to(self.device), batch2.batch.to(self.device))
            loss = self.loss_cl(x1, x2)

            loss.backward()
            optimizer.step()

            train_loss_accum += float(loss.detach().cpu().item())
            total_step = total_step + 1

        return train_loss_accum / total_step

    def pretrain(self, batch_size=10, aug1='dropN', aug2="permE", aug_ratio=None, lr=0.01, decay=0.0001, epochs=100):
        self.to(self.device)
        loader1, loader2 = self.get_loader(self.graph_list, batch_size, aug1=aug1, aug2=aug2)
        optimizer = Adam(self.parameters(), lr=lr, weight_decay=decay)

        param_grid = {
        'learning_rate': 10 ** np.linspace(-3, -1, 1000),
        'weight_decay':  10 ** np.linspace(-5, -6, 1000)}
        params = {k: random.choice(v) for k, v in param_grid.items()}
        params['learning_rate'] =  0.020384933982524632
        params['weight_decay'] = 7.689283720758305e-06

        if self.dataset_name == 'CiteSeer' or self.dataset_name == 'Cora':
            params['learning_rate'] =  0.03307649780744241
            params['weight_decay'] = 5.232614239486667e-06


        if self.is_tda:
            folder = "/home/pliang/GraphPrompt/ProG_landmark_test/Experiment/pre_py_tda/{}".format(self.dataset_name)
            if not os.path.exists(folder):
                os.makedirs(folder)
            pre_train_model_path = folder + "/{}.{}.{}.{}.{}_{}.pth".format('GCL', self.gnn_type, str(self.hid_dim) + 'hidden_dim', str(self.learning_rate) + 'lr', self.pos_thresh, self.neg_thresh)
        else:
            folder = "/home/pliang/GraphPrompt/ProG_landmark_test/Experiment/pre_py/{}".format(self.dataset_name)
            if not os.path.exists(folder):
                os.makedirs(folder)
            pre_train_model_path = folder + "/{}.{}.{}.{}.pth".format('GCL', self.gnn_type, str(self.hid_dim) + 'hidden_dim', str(self.learning_rate) + 'lr')
        

        data, input_dim, output_dim = load4node(self.dataset_name)   
        data = data.to(self.device)
        graphs_list = load_induced_graph(self.dataset_name, data, self.device) 

        if not os.path.exists(pre_train_model_path):
            train_loss_min = 1000000
            patience = 10
            cnt_wait = 0

            for epoch in range(1, epochs + 1):  # 1..100
                train_loss = self.train_graphcl(loader1, loader2, optimizer)
                
                if epoch == 1: print("***epoch: {}/{} | train_loss: {:.8}".format(epoch, epochs, train_loss))
                if np.isnan(train_loss):
                    print("++++++++++++++++ TRAIN_LOSS NaN")
                    ray.train.report({"acc_1_shot": 0, 
                          "acc_5_shot": 0, 
                          "acc_10_shot": 0,
                          "std_1_shot":  0, 
                          "std_5_shot":  0, 
                          "std_10_shot": 0})
                    return
      
                    
                if train_loss_min > train_loss:
                    train_loss_min = train_loss
                    best_weights = copy.deepcopy(self.gnn.state_dict())
                    cnt_wait = 0
                else:
                    cnt_wait += 1
                    if cnt_wait == patience:
                        break
    
            print("***epoch: {}/{} | train_loss: {:.8}".format(epoch, epochs, train_loss))
    
    
            torch.save(best_weights, pre_train_model_path)
            print("+++model saved ! {}.{}.{}.{}.pth".format(self.dataset_name, 'GraphCL', self.gnn_type, str(self.hid_dim) + 'hidden_dim'))
        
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