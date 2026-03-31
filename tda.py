import numpy as np
import gudhi as gd
import collections
import collections.abc
import networkx as nx
from tqdm import tqdm
from persim import wasserstein

import torch
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.datasets import Planetoid, WebKB



def edge_weight_func(features_array):
    edge_weight_mat = np.zeros(shape = (features_array.shape[0],features_array.shape[0]), dtype= np.float32)
    for i in range(features_array.shape[0]-1):
        for j in range(i+1, features_array.shape[0]):
            sources = features_array[i, :]
            targets = features_array[j, :]
            intersection = np.logical_and(sources, targets)
            union = np.logical_or(sources, targets)

            if intersection.sum() / union.sum() == 1.:
                edge_weight_mat[i, j] = 1e-3
                edge_weight_mat[j, i] = 1e-3
            else:
                edge_weight_mat[i, j] = 1. - intersection.sum() / union.sum()
                edge_weight_mat[j, i] = 1. - intersection.sum() / union.sum()
    return edge_weight_mat



def edge_index_to_dense_matrix(edge_index: torch.LongTensor, num_node: int):
    node_idx = torch.LongTensor([i for i in range(num_node)])
    self_loop = torch.stack([node_idx, node_idx], dim=0)
    edge_index = torch.cat([edge_index, self_loop], dim=1)
    sp_adj = torch.sparse.FloatTensor(edge_index, torch.ones(edge_index.size(1)), torch.Size((num_node, num_node)))
    return sp_adj.to_dense().numpy()


def k_th_order_weighted_subgraph_landmarks(adj_mat, w_adj_mat, k, landmarks):
    print("\nBegin k-th subgraph extraction...")
    output = list()
    G = nx.from_numpy_array(adj_mat)
    for i in tqdm(range(adj_mat.shape[0])):
        if i in landmarks:
            v_labels = [name for name, value in nx.single_source_shortest_path_length(G, i, cutoff=k).items()]
            tmp_subgraph = w_adj_mat[np.ix_(v_labels, v_labels)]
            output.append(tmp_subgraph)
        else:
            output.append([])
    print("Done k-th subgraph extraction!")
    return output

def k_th_order_weighted_subgraph(adj_mat, w_adj_mat, k):
    print("\nBegin k-th subgraph extraction...")
    output = list()
    G = nx.from_numpy_array(adj_mat)
    for i in tqdm(range(adj_mat.shape[0])):
        v_labels = [name for name, value in nx.single_source_shortest_path_length(G, i, cutoff=k).items()]
        tmp_subgraph = w_adj_mat[np.ix_(v_labels, v_labels)]
        output.append(tmp_subgraph)
    print("Done k-th subgraph extraction!")
    return output


def simplicial_complex_dgm(target_matrix):
    rips_complex = gd.RipsComplex(distance_matrix=target_matrix, max_edge_length=1.)
    simplex_tree = rips_complex.create_simplex_tree(max_dimension=2)
    diag = simplex_tree.persistence(homology_coeff_field=2, min_persistence=0)
    diag = np.array([i[1] for i in diag])
    res = np.zeros(shape=(diag.shape[0],2), dtype= np.float32) 
    for i in range(diag.shape[0]):
        if np.isfinite(diag[i][1]):
            res[i, :] = diag[i]
    return res


dataname = 'Cora'
topk = 80
is_landmarks = True

print("Data: ", dataname)
if dataname in ['PubMed', 'CiteSeer', 'Cora']:
    dataset = Planetoid(root='data/Planetoid', name=dataname, transform=NormalizeFeatures())
    data = dataset[0]
 
elif dataname in ['Wisconsin', 'Texas', 'Cornell']:
    dataset = WebKB(root='data/'+dataname, name=dataname)
    data = dataset[0]


elif dataname == "Cora_Text":
    data = torch.load("data/Cora/cora_random_sbert.pt", map_location='cpu')
    degree = torch.load("data/Cora/density_x_2708_7.pt", map_location='cpu')

adj = edge_index_to_dense_matrix(data.edge_index, data.x.size(0))
adj_array = adj.astype(np.float32)



if is_landmarks:
    # select landmarks based on the highest% of degree
    counter = collections.defaultdict(int)
    if dataname != "Cora_Text":
        degree = np.sum(adj_array, axis=0)
        print(collections.Counter(degree))
    thresh = np.percentile(degree, topk)
    print("top%: ", topk)
    print("Thresh: ", thresh)
    landmarks = np.where(degree>=thresh)[0]
    print("Total number of landmarks: ", len(landmarks))
print("Total number of nodes: ", data.x.size(0))

# To get node_similarity_matrix.npy, please run edge_weight_func on node feature matrix
print("\nBegin node similarity matrix calculation...")
if dataname == "Cora_Text":
    node_similarity_matrix = torch.sqrt(torch.cdist(data.x, data.x, p=2))/data.x.shape[1]
else:
    node_similarity_matrix = edge_weight_func(data.x.numpy())


print("Done node similarity matrix calculation!")
k_hop = 3
if is_landmarks:
    k_hop_subgraphs = k_th_order_weighted_subgraph_landmarks(adj_mat = adj_array, w_adj_mat= node_similarity_matrix, k = k_hop, landmarks=landmarks)
else:
    k_hop_subgraphs = k_th_order_weighted_subgraph(adj_mat = adj_array, w_adj_mat= node_similarity_matrix, k = k_hop)

  

power_filtration_dgms = list()

print("\nBegin TDA...")

if is_landmarks:
    for i in tqdm(range(len(k_hop_subgraphs))):
        # TDA if node i in landmarks 
        if i in landmarks:
            power_filtration_dgm = simplicial_complex_dgm(k_hop_subgraphs[i])
            if power_filtration_dgm.size == 0:
                power_filtration_dgms.append(np.array([]))
            else:
                power_filtration_dgms.append(power_filtration_dgm)
        else:
            power_filtration_dgms.append(np.array([]))
else:
    for i in tqdm(range(len(k_hop_subgraphs))):
        power_filtration_dgm = simplicial_complex_dgm(k_hop_subgraphs[i])
        if power_filtration_dgm.size == 0:
            power_filtration_dgms.append(np.array([]))
        else:
            power_filtration_dgms.append(power_filtration_dgm)
print("Done TDA!")


power_dgms = power_filtration_dgms


# for any pair of landmarks
# wasserstein distances calculation
print("\nBegin compute wd(i,j)...")

wasserstein_distances = np.zeros(adj_array.shape, dtype = np.float32)
#cnt = 0
if is_landmarks:
    for i in tqdm(landmarks):
        for j in landmarks:
            wasserstein_distances[i, j] = wasserstein(power_dgms[i], power_dgms[j])
else:
    for i in tqdm(range(data.x.size(0))):
        for j in range(data.x.size(0)):
            wasserstein_distances[i, j] = wasserstein(power_dgms[i], power_dgms[j])
print("Done compute wd(i,j)!\n")

print(wasserstein_distances)
if is_landmarks:
    np.savez(dataname + '_wd_of_landmarks', wasserstein_distances)
else:
    np.savez(dataname + '_wd', wasserstein_distances)

