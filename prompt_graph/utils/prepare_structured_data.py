import torch 
from torch_geometric.utils import structured_negative_sampling
from torch_geometric.data import Data

def prepare_structured_data(graph_data: Data, topo_edge_index):
    r"""Prepare structured <i,k,j> format link prediction data"""
    node_idx = torch.LongTensor([i for i in range(graph_data.num_nodes)])
    self_loop = torch.stack([node_idx, node_idx], dim=0)

    #edge_index = torch.cat([graph_data.edge_index, self_loop], dim=1)
    edge_index = torch.cat([topo_edge_index, self_loop], dim=1)
    edge_index = torch.unique(edge_index.transpose(1,0), dim=0)
    edge_index = edge_index.transpose(1,0) 

   
    v, a, b = structured_negative_sampling(edge_index, graph_data.num_nodes)
    data = torch.stack([v, a, b], dim=1)
    #print("*** graph_data.edge_index", graph_data.edge_index.shape)
    #print("*** after",  edge_index.shape, data.shape)
    #print(MM)
    # (num_edge, 3)
    #   for each entry (i,j,k) in data, (i,j) is a positive sample while (i,k) forms a negative sample
    return data
