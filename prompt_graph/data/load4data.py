import torch
import pickle as pk
from random import shuffle
import random
from torch_geometric.datasets import Planetoid, Amazon, Reddit, WikiCS, Flickr, WebKB, Actor
from torch_geometric.datasets import TUDataset
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.utils import to_undirected
from torch_geometric.loader.cluster import ClusterData
from torch_geometric.data import Data,Batch
from torch_geometric.utils import negative_sampling
import os
from ogb.nodeproppred import PygNodePropPredDataset
from ogb.graphproppred import PygGraphPropPredDataset
import numpy as np

def node_sample_and_save(dset_name, data, k, folder, num_classes):
    labels = data.y.to('cpu')
    
    num_test = int(0.9 * data.num_nodes)
    if num_test < 1000:
        num_test = int(0.7 * data.num_nodes)
    if dset_name == "Texas":
        num_test = int(0.5 * data.num_nodes)
    test_idx = torch.randperm(data.num_nodes)[:num_test]
    test_labels = labels[test_idx]
    
    remaining_idx = torch.randperm(data.num_nodes)[num_test:]
    remaining_labels = labels[remaining_idx]
    
    train_idx = torch.cat([remaining_idx[remaining_labels == i][:k] for i in range(num_classes)])
    shuffled_indices = torch.randperm(train_idx.size(0))
    train_idx = train_idx[shuffled_indices]
    train_labels = labels[train_idx]

    torch.save(train_idx, os.path.join(folder, 'train_idx.pt'))
    torch.save(train_labels, os.path.join(folder, 'train_labels.pt'))
    torch.save(test_idx, os.path.join(folder, 'test_idx.pt'))
    torch.save(test_labels, os.path.join(folder, 'test_labels.pt'))



def graph_sample_and_save(dataset, k, folder, num_classes):
    num_graphs = len(dataset)
    num_test = int(0.8 * num_graphs)

    labels = torch.tensor([graph.y.item() for graph in dataset])

    all_indices = torch.randperm(num_graphs)
    test_indices = all_indices[:num_test]
    torch.save(test_indices, os.path.join(folder, 'test_idx.pt'))
    test_labels = labels[test_indices]
    torch.save(test_labels, os.path.join(folder, 'test_labels.pt'))

    remaining_indices = all_indices[num_test:]

    train_indices = []
    for i in range(num_classes):
        class_indices = [idx for idx in remaining_indices if labels[idx].item() == i]
        selected_indices = class_indices[:k] 
        train_indices.extend(selected_indices)

    train_indices = torch.tensor(train_indices)
    shuffled_indices = torch.randperm(train_indices.size(0))
    train_indices = train_indices[shuffled_indices]
    torch.save(train_indices, os.path.join(folder, 'train_idx.pt'))
    train_labels = labels[train_indices]
    torch.save(train_labels, os.path.join(folder, 'train_labels.pt'))



def node_degree_as_features(data_list):
    from torch_geometric.utils import degree
    for data in data_list:
        deg = degree(data.edge_index[0], dtype=torch.long)

        deg = deg.view(-1, 1).float()
        
        if data.x is None:
            data.x = deg
        else:
            data.x = torch.cat([data.x, deg], dim=1)



def load4graph(dataset_name, shot_num= 10, num_parts=None, pretrained=False):
    r"""A plain old python object modeling a batch of graphs as one big
        (dicconnected) graph. With :class:`torch_geometric.data.Data` being the
        base class, all its methods can also be used here.
        In addition, single graphs can be reconstructed via the assignment vector
        :obj:`batch`, which maps each node to its respective graph identifier.
        """

    if dataset_name in ['MUTAG', 'ENZYMES', 'COLLAB', 'PROTEINS', 'IMDB-BINARY', 'REDDIT-BINARY', 'COX2', 'BZR', 'PTC_MR', 'DD']:
        dataset = TUDataset(root='/home/pliang/GraphPrompt/ProG_landmark_test/data/TUDataset', name=dataset_name)
        input_dim = dataset.num_features
        out_dim = dataset.num_classes

        torch.manual_seed(12345)
        dataset = dataset.shuffle()
        graph_list = [data for data in dataset]

        if dataset_name in ['COLLAB', 'IMDB-BINARY', 'REDDIT-BINARY']:
            graph_list = [g for g in graph_list]
            node_degree_as_features(graph_list)
            input_dim = graph_list[0].x.size(1)        
 

        if(pretrained==True):
            return input_dim, out_dim, graph_list
        else:
            return input_dim, out_dim, dataset
        
    if dataset_name in ['ogbg-ppa', 'ogbg-molhiv', 'ogbg-molpcba', 'ogbg-code2']:
        dataset = PygGraphPropPredDataset(name = dataset_name, root='./dataset')
        input_dim = dataset.num_features
        out_dim = dataset.num_classes

        torch.manual_seed(12345)
        dataset = dataset.shuffle()
        graph_list = [data for data in dataset]

        graph_list = [g for g in graph_list]
        node_degree_as_features(graph_list)
        input_dim = graph_list[0].x.size(1)

        for g in graph_list:
            g.y = g.y.squeeze(0)

        if(pretrained==True):
            return input_dim, out_dim, graph_list
        else:
            return input_dim, out_dim, dataset        

    
def load4node(dataname):
    print(dataname)
    if dataname == 'Cora_Text':
        data = torch.load("/home/pliang/GraphPrompt/ProG_landmark_test/data/Cora_Text/cora_random_sbert.pt", map_location='cpu')
        input_dim = data.num_features
        out_dim = len(data.label_names)
    elif dataname in ['PubMed', 'CiteSeer', 'Cora']:
        dataset = Planetoid(root='/home/pliang/GraphPrompt/ProG_landmark_test/data/Planetoid', name=dataname, transform=NormalizeFeatures())
        data = dataset[0]
        input_dim = dataset.num_features
        out_dim = dataset.num_classes
    elif dataname in ['Computers', 'Photo']:
        dataset = Amazon(root='/home/pliang/GraphPrompt/ProG_landmark_test/data/amazon', name=dataname)
        data = dataset[0]
        input_dim = dataset.num_features
        out_dim = dataset.num_classes
    elif dataname == 'Reddit':
        dataset = Reddit(root='/home/pliang/GraphPrompt/ProG_landmark_test/data/Reddit')
        data = dataset[0]
        input_dim = dataset.num_features
        out_dim = dataset.num_classes
    elif dataname == 'WikiCS':
        dataset = WikiCS(root='/home/pliang/GraphPrompt/ProG_landmark_test/data/WikiCS')
        data = dataset[0]
        input_dim = dataset.num_features
        out_dim = dataset.num_classes
    elif dataname == 'Flickr':
        dataset = Flickr(root='/home/pliang/GraphPrompt/ProG_landmark_test/data/Flickr')
        data = dataset[0]
        input_dim = dataset.num_features
        out_dim = dataset.num_classes
    elif dataname in ['Wisconsin', 'Texas', 'Cornell']:
        dataset = WebKB(root='/home/pliang/GraphPrompt/ProG_landmark_test/data/'+dataname, name=dataname)
        data = dataset[0]
        input_dim = dataset.num_features
        out_dim = dataset.num_classes
    elif dataname == 'Actor':
        dataset = Actor(root='/home/pliang/GraphPrompt/ProG_landmark_test/data/Actor')
        data = dataset[0]
        input_dim = dataset.num_features
        out_dim = dataset.num_classes
    elif dataname == 'ogbn-arxiv':
        dataset = PygNodePropPredDataset(name='ogbn-arxiv', root='./dataset')
        data = dataset[0]
        input_dim = data.x.shape[1]
        out_dim = dataset.num_classes


    return data, input_dim, out_dim



def extract_topo_adj(dataname, pos_thresh, neg_thresh):
    if dataname == "Cora":
        #wd = np.load('/home/pliang/GraphPrompt/ProG_landmark_test/data/Planetoid/Cora/Cora_ML_Wasserstein_Distance_Matrix.npz', allow_pickle = True)['arr_0']
        wd = np.load('/home/pliang/GraphPrompt/ProG_landmark_test/data/Planetoid/Cora/Cora_wd_of_landmarks.npz', allow_pickle = True)['arr_0']
    elif dataname == "CiteSeer":
        #wd = np.load('/home/pliang/GraphPrompt/ProG_landmark_test/data/Planetoid/CiteSeer/CiteSeer_Wasserstein_Distance_Matrix.npz', allow_pickle = True)['arr_0']
        wd = np.load('/home/pliang/GraphPrompt/ProG_landmark_test/data/Planetoid/CiteSeer/CiteSeer_wd_of_landmarks.npz', allow_pickle = True)['arr_0']
    elif dataname == "PubMed":
        #wd = np.load('/home/pliang/GraphPrompt/ProG_landmark_test/data/Planetoid/PubMed/PubMed_Wasserstein_Distance_Matrix.npz', allow_pickle = True)['arr_0']
        wd = np.load('/home/pliang/GraphPrompt/ProG_landmark_test/data/Planetoid/PubMed/PubMed_wd_of_landmarks.npz', allow_pickle = True)['arr_0']
    elif dataname == "Wisconsin":
        wd = np.load('/home/pliang/GraphPrompt/ProG_landmark_test/data/Wisconsin/wisconsin/Wisconsin_wd.npz', allow_pickle = True)['arr_0']
    elif dataname == "Texas":
        wd = np.load('/home/pliang/GraphPrompt/ProG_landmark_test/data/Texas/texas/Texas_wd.npz', allow_pickle = True)['arr_0']
    elif dataname == "Cornell":
        wd = np.load('/home/pliang/GraphPrompt/ProG_landmark_test/data/Cornell/cornell/Cornell_wd.npz', allow_pickle = True)['arr_0']
    elif dataname == 'Cora_Text':
        wd = np.load('/home/pliang/GraphPrompt/ProG_landmark_test/data/Cora_Text/Cora_Text_wd_of_landmarks.npz', allow_pickle = True)['arr_0']


    wd_of_landmarks = wd[np.nonzero(wd)]
    print(np.min(wd_of_landmarks), np.max(wd_of_landmarks))
    
    wd_pos_thresh = np.percentile(wd_of_landmarks, pos_thresh)
    wd_neg_thresh = np.percentile(wd_of_landmarks, neg_thresh)


    print("---> TDA criteria:  thresh_pos: {}, thresh_neg: {}".format(pos_thresh, neg_thresh))

    wd = torch.tensor(wd)
    pos_edge_x, pos_edge_y = torch.where((wd > 0) & (wd < wd_pos_thresh))
    pos_edge = torch.stack([pos_edge_x, pos_edge_y], dim=0)

    neg_edge_x, neg_edge_y = torch.where(wd >= wd_neg_thresh)
    neg_edge = torch.stack([neg_edge_x, neg_edge_y], dim=0)
    print("---> TDA pos_edge: ", pos_edge.shape, "\t neg_edge: ", neg_edge.shape)
    return pos_edge, neg_edge 
    


def load4link_prediction_single_graph(dataname, is_tda, pos_thresh, neg_thresh, num_per_samples=1, is_sym=True):
    data, input_dim, output_dim = load4node(dataname)
    
    print("data.edge_index: ", data.edge_index.shape)    
    print("is tda? ", is_tda)
    print("is_sym? ", is_sym) 
    
    if data.is_directed():
        row, col = data.edge_index
        row, col = torch.cat([row, col], dim=0), torch.cat([col, row], dim=0)
        edge_index = torch.stack([row, col], dim=0)
    else:
        edge_index = data.edge_index
   

    
    if is_tda:
        topo_pos_edge, topo_neg_edge = extract_topo_adj(dataname, pos_thresh, neg_thresh)
        r''' add pos_edge to and drop pos_edge from edge_index '''
        adj = torch.zeros(data.x.size(0), data.x.size(0))
        adj[edge_index[0], edge_index[1]] = adj[edge_index[0], edge_index[1]] + 1
        adj[topo_pos_edge[0], topo_pos_edge[1]] = adj[topo_pos_edge[0], topo_pos_edge[1]] + 1
        adj = torch.clamp(adj, 0, 1)

        adj[topo_neg_edge[0], topo_neg_edge[1]] = adj[topo_neg_edge[0], topo_neg_edge[1]] - 1
        adj = torch.clamp(adj, 0, 1)

        adj = adj.to_sparse()
        edge_index = adj.indices()


    # edge_index for message-passing in GNNs 
    topo_edge_index = edge_index

    neg_edge_index = negative_sampling(
        edge_index=topo_edge_index,
        num_nodes=data.num_nodes,
        num_neg_samples=topo_edge_index.size(1) * num_per_samples,
    )

    edge_index = torch.cat([topo_edge_index, neg_edge_index], dim=-1)
    edge_label = torch.cat([torch.ones(topo_edge_index.size(1)), torch.zeros(neg_edge_index.size(1))], dim=0)
  


    #if not is_tda: 
    #    sample_neg_edge = negative_sampling(
    #        edge_index=edge_index,
    #        num_nodes=data.num_nodes,
    #        num_neg_samples=data.num_edges * num_per_samples,
    #        )
    #    
    #    pos_edge = data.edge_index
    #    neg_edge = sample_neg_edge
    #    edge_index = torch.cat([data.edge_index, sample_neg_edge], dim=-1)
    #    edge_label = torch.cat([torch.ones(data.num_edges), torch.zeros(sample_neg_edge.size(1))], dim=0)
    #
    #else:
    #    n_sample_neg = edge_index.size(1)-topo_neg_edge.size(1)
    #    print(n_sample_neg)
    #    if n_sample_neg > 0:
    #        sample_neg_edge = negative_sampling(
    #            edge_index=edge_index,
    #            num_nodes=data.num_nodes,
    #            num_neg_samples=n_sample_neg * num_per_samples,
    #            )
    #        neg_edge = torch.cat([topo_neg_edge, sample_neg_edge], dim=-1)
    #    else: 
    #        neg_edge = topo_neg_edge
    #    
    #    pos_edge = edge_index
    #    # edge_index for pos & neg training sample 
    #    edge_index = torch.cat([pos_edge, neg_edge], dim=-1)
    #    edge_label = torch.cat([torch.ones(pos_edge.size(1)), torch.zeros(neg_edge.size(1))], dim=0)
    #
    #print("---> Pos_sample: {};  Neg_sample: {} ".format(pos_edge.shape, neg_edge.shape))

    return data, edge_label, edge_index, input_dim, output_dim, topo_edge_index




class GraphDataset(object):
    def __init__(self, dataname, dataset, pos_thresh, neg_thresh, is_tda = False):
        self.dataname = dataname
        self.dataset = dataset
        self.pos_thresh = pos_thresh
        self.neg_thresh = neg_thresh
        self.is_tda = is_tda
        if is_tda:
            self.extract_topo_adj_single_graph()
    
    def load_wd(self):
        if self.dataname == "MUTAG":
            wd_dict = np.load('/home/pliang/GraphPrompt/ProG_landmark_test/data/TUDataset/MUTAG/MUTAG_wd.npz')

        elif self.dataname == "PROTEINS":
            wd_dict = np.load('/home/pliang/GraphPrompt/ProG_landmark_test/data/TUDataset/PROTEINS/PROTEINS_wd.npz')

        return wd_dict
 
    def extract_topo_adj_single_graph(self):
        wd_dict = self.load_wd()
        self.topo_edge_index = []

        for i in range(len(self.dataset)): 
            edge_index = self.dataset[i].edge_index
            wd = wd_dict[str(i)]
            if np.count_nonzero(wd) > 0:
                wd_nonzero = wd[np.nonzero(wd)]
        
                # get threshold to add or remove an edge
                wd_pos_thresh = np.percentile(wd_nonzero, self.pos_thresh)
                wd_neg_thresh = np.percentile(wd_nonzero, self.neg_thresh)
                
                # get pos_topo_edge, and neg_topo_edge based on threshold
                wd = torch.tensor(wd)
                pos_edge_x, pos_edge_y = torch.where((wd > 0) & (wd < wd_pos_thresh))
                neg_edge_x, neg_edge_y = torch.where(wd >= wd_neg_thresh)
                
                # merge edge_index, pos_topo_edge, and neg_topo_edge
                adj = torch.zeros(wd.shape)
                adj[edge_index[0], edge_index[1]] += 1 
                adj[pos_edge_x, pos_edge_y] += 1
                adj[neg_edge_x, neg_edge_y] -= 1
                adj = torch.where(adj>=1, 1, 0)
    
                # new edge_index with TDA 
                topo_edge_index = adj.nonzero().transpose(1,0)
    
                pos_edge = torch.stack([pos_edge_x, pos_edge_y], dim=0)
                neg_edge = torch.stack([neg_edge_x, neg_edge_y], dim=0)
                print("---> TDA pos_thresh: {}, pos_edge: {},   neg_thresh: {}, neg_ege: {}".format(wd_pos_thresh, pos_edge.shape, wd_neg_thresh, neg_edge.shape))
                self.topo_edge_index.append(topo_edge_index)
            else:
                self.topo_edge_index.append(edge_index)


    def __getitem__(self, index):
        data = self.dataset[index]
        if self.is_tda:
            data.topo_edge_index = self.topo_edge_index[index]
        else:
            data.topo_edge_index = data.edge_index 
        return data 
    
    def __len__(self):
        return len(self.dataset)



def load4link_prediction_multi_graph(dataset_name, is_tda, pos_thresh, neg_thresh, num_per_samples=1):
    if dataset_name in ['MUTAG', 'ENZYMES', 'COLLAB', 'PROTEINS', 'IMDB-BINARY', 'REDDIT-BINARY', 'COX2', 'BZR', 'PTC_MR', 'DD']:
        dataset = TUDataset(root='/home/pliang/GraphPrompt/ProG_landmark_test/data/TUDataset', name=dataset_name)

    if dataset_name in ['ogbg-ppa', 'ogbg-molhiv', 'ogbg-molpcba', 'ogbg-code2']:
        dataset = PygGraphPropPredDataset(name = dataset_name, root='./dataset')
    
    input_dim = dataset.num_features
    output_dim = 2 # link prediction的输出维度应该是2，0代表无边，1代表右边

    if dataset_name in ['COLLAB', 'IMDB-BINARY', 'REDDIT-BINARY']:
        dataset = [g for g in dataset]
        node_degree_as_features(dataset)
        input_dim = dataset[0].x.size(1)

    elif dataset_name in ['ogbg-ppa', 'ogbg-molhiv', 'ogbg-molpcba', 'ogbg-code2']:
        dataset = [g for g in dataset]
        node_degree_as_features(dataset)
        input_dim = dataset[0].x.size(1)
        for g in dataset:
            g.y = g.y.squeeze(1)
    
    print("is_tda: ", is_tda)

    dataset = GraphDataset(dataset_name, dataset, pos_thresh, neg_thresh, is_tda)
    data = Batch.from_data_list(dataset)
    

    r"""Perform negative sampling to generate negative neighbor samples"""
    if data.is_directed():
        row, col = data.edge_index
        row, col = torch.cat([row, col], dim=0), torch.cat([col, row], dim=0)
        edge_index = torch.stack([row, col], dim=0)
    else:
        edge_index = data.topo_edge_index
    
        
    neg_edge_index = negative_sampling(
        edge_index=edge_index,
        num_nodes=data.num_nodes,
        num_neg_samples=edge_index.size(1) * num_per_samples,
    )
    
    
    edge_label = torch.cat([torch.ones(edge_index.size(1)), torch.zeros(neg_edge_index.size(1))], dim=0)
    edge_index = torch.cat([edge_index, neg_edge_index], dim=-1)
     
    
    return data, edge_label, edge_index, input_dim, output_dim



def load4link_prediction_multi_large_scale_graph(dataset_name, num_per_samples=1):
    if dataset_name in ['ogbg-ppa', 'ogbg-molhiv', 'ogbg-molpcba', 'ogbg-code2']:
        dataset = PygGraphPropPredDataset(name = dataset_name, root='./dataset')
    
    input_dim = dataset.num_features
    output_dim = 2 # link prediction的输出维度应该是2，0代表无边，1代表右边

    dataset = [g for g in dataset]
    node_degree_as_features(dataset)
    input_dim = dataset[0].x.size(1)
    for g in dataset:
        g.y = g.y.squeeze(1)

    batch_graph_num = 20000
    split_num = int(len(dataset)/batch_graph_num)
    data_list = []
    edge_label_list = []
    edge_index_list = []
    for i in range(split_num+1):
        if(i==0):
            data = Batch.from_data_list(dataset[0:batch_graph_num])
        elif(i<=split_num):
            data = Batch.from_data_list(dataset[i*batch_graph_num:(i+1)*batch_graph_num])
        elif len(dataset)>((i-1)*batch_graph_num):
            data = Batch.from_data_list(dataset[i*batch_graph_num:(i+1)*batch_graph_num])
        

        data_list.append(data)
        
        r"""Perform negative sampling to generate negative neighbor samples"""
        if data.is_directed():
            row, col = data.edge_index
            row, col = torch.cat([row, col], dim=0), torch.cat([col, row], dim=0)
        elif(i<=split_num):
            data = Batch.from_data_list(dataset[i*batch_graph_num:(i+1)*batch_graph_num])
        elif len(dataset)>((i-1)*batch_graph_num):
            data = Batch.from_data_list(dataset[i*batch_graph_num:(i+1)*batch_graph_num])
        

        data_list.append(data)
        
        r"""Perform negative sampling to generate negative neighbor samples"""
        if data.is_directed():
            row, col = data.edge_index
            row, col = torch.cat([row, col], dim=0), torch.cat([col, row], dim=0)
            edge_index = torch.stack([row, col], dim=0)
        else:
            edge_index = data.edge_index
            
        neg_edge_index = negative_sampling(
            edge_index=edge_index,
            num_nodes=data.num_nodes,
            num_neg_samples=data.num_edges * num_per_samples,
        )

        edge_index = torch.cat([data.edge_index, neg_edge_index], dim=-1)
        edge_label = torch.cat([torch.ones(data.num_edges), torch.zeros(neg_edge_index.size(1))], dim=0)
    
    return data, edge_label, edge_index, input_dim, output_dim

# used in pre_train.py
def NodePretrain(dataname, num_parts=200, is_tda=False, pos_thresh=0, neg_thresh=300):
    data, input_dim, _ = load4node(dataname)

    print("data.edge_index: ", data.edge_index.shape)    
    print("is tda? ", is_tda)
    edge_index = data.edge_index

    if is_tda:
        topo_pos_edge, topo_neg_edge = extract_topo_adj(dataname, pos_thresh, neg_thresh)
        r''' add pos_edge to and drop pos_edge from edge_index '''
        adj = torch.zeros(data.x.size(0), data.x.size(0))
        adj[edge_index[0], edge_index[1]] = adj[edge_index[0], edge_index[1]] + 1
        adj[topo_pos_edge[0], topo_pos_edge[1]] = adj[topo_pos_edge[0], topo_pos_edge[1]] + 1
        adj = torch.clamp(adj, 0, 1)

        adj[topo_neg_edge[0], topo_neg_edge[1]] = adj[topo_neg_edge[0], topo_neg_edge[1]] - 1
        adj = torch.clamp(adj, 0, 1)

        adj = adj.to_sparse()
        edge_index = adj.indices()
    
    topo_edge_index = edge_index

    x = data.x.detach()
    edge_index = to_undirected(edge_index)
    data = Data(x=x, edge_index=edge_index)
        
    graph_list = list(ClusterData(data=data, num_parts=num_parts))

    return graph_list, input_dim, topo_edge_index
