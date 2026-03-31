import os 
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"



from prompt_graph.pretrain import Gprompt_GPPT_Task, Gprompt_All_in_One, GCL_GPPT, GCL_Gprompt, GPPT_Gprompt, GPPT_All_in_One

from prompt_graph.utils import seed_everything
from prompt_graph.utils import get_args

import torch
import ray
from ray import train, tune
from ray.tune.search.hyperopt import HyperOptSearch
from ray.train import RunConfig
from ray.tune import CLIReporter



ray.shutdown()
context = ray.init(_temp_dir="ray_temp")

args = get_args()
seed_everything(args.seed)


def objective(config):
    if args.task == 'GPPT_Gprompt':
        if args.tda:
            pt = GPPT_Gprompt( lr = config["lr"],  shot_num = args.shot_num,  dataset_name = args.dataset_name, gnn_type = args.gnn_type,  hid_dim = args.hid_dim,  gln = args.num_layer,  num_epoch = args.epochs,  device = args.device,  is_tda = args.tda,  pos_thresh = config["pos_thresh"],  neg_thresh = config["neg_thresh"])
        else:
            pt = GPPT_Gprompt( lr = config["lr"],  shot_num = args.shot_num,  dataset_name = args.dataset_name, gnn_type = args.gnn_type,  hid_dim = args.hid_dim,  gln = args.num_layer,  num_epoch = args.epochs,  device = args.device,  is_tda = args.tda)
    
    if args.task == 'GPPT_AllinOne':
        if args.tda:
            pt = GPPT_All_in_One( lr = config["lr"],  shot_num = args.shot_num,  dataset_name = args.dataset_name, gnn_type = args.gnn_type,  hid_dim = args.hid_dim,  gln = args.num_layer,  num_epoch = args.epochs,  device = args.device,  is_tda = args.tda,  pos_thresh = config["pos_thresh"],  neg_thresh = config["neg_thresh"])
        else:
            pt = GPPT_All_in_One( lr = config["lr"],  shot_num = args.shot_num,  dataset_name = args.dataset_name, gnn_type = args.gnn_type,  hid_dim = args.hid_dim,  gln = args.num_layer,  num_epoch = args.epochs,  device = args.device,  is_tda = args.tda)
    

    if args.task == 'Gprompt_AllinOne':
        if args.tda:
            pt = Gprompt_All_in_One( lr=config["lr"], pos_thresh=config["pos_thresh"], neg_thresh=config["neg_thresh"], shot_num= args.shot_num, dataset_name = args.dataset_name, gnn_type = args.gnn_type, hid_dim = args.hid_dim, gln = args.num_layer, num_epoch=args.epochs, device=args.device, is_tda=args.tda, )
        else:
            pt = Gprompt_All_in_One( lr=config["lr"], shot_num= args.shot_num, dataset_name = args.dataset_name, gnn_type = args.gnn_type, hid_dim = args.hid_dim, gln = args.num_layer, num_epoch=args.epochs, device=args.device, is_tda=args.tda, )
            
    if args.task == 'Gprompt_GPPT':
        if args.tda:
            pt = Gprompt_GPPT_Task( lr=config["lr"], pos_thresh=config["pos_thresh"], neg_thresh=config["neg_thresh"], shot_num= args.shot_num, dataset_name = args.dataset_name, gnn_type = args.gnn_type, hid_dim = args.hid_dim, gln = args.num_layer, num_epoch=args.epochs, device=args.device, is_tda=args.tda, )
        else:
            pt = Gprompt_GPPT_Task( lr=config["lr"],  shot_num= args.shot_num, dataset_name = args.dataset_name, gnn_type = args.gnn_type, hid_dim = args.hid_dim, gln = args.num_layer, num_epoch=args.epochs, device=args.device, is_tda=args.tda, )
    
    if args.task == 'GCL_GPPT':
        if args.tda:
            pt = GCL_GPPT( lr=config["lr"], pos_thresh=config["pos_thresh"], neg_thresh=config["neg_thresh"], shot_num= args.shot_num, dataset_name = args.dataset_name, gnn_type = args.gnn_type, hid_dim = args.hid_dim, gln = args.num_layer, num_epoch=args.epochs, device=args.device, is_tda=args.tda, )
        else:
            pt = GCL_GPPT( lr=config["lr"],  shot_num= args.shot_num, dataset_name = args.dataset_name, gnn_type = args.gnn_type, hid_dim = args.hid_dim, gln = args.num_layer, num_epoch=args.epochs, device=args.device, is_tda=args.tda, )
    
    if args.task == 'GCL_Gprompt':
        if args.tda:
            pt = GCL_Gprompt( lr=config["lr"], pos_thresh=config["pos_thresh"], neg_thresh=config["neg_thresh"], shot_num= args.shot_num, dataset_name = args.dataset_name, gnn_type = args.gnn_type, hid_dim = args.hid_dim, gln = args.num_layer, num_epoch=args.epochs, device=args.device, is_tda=args.tda, )
        else:
            pt = GCL_Gprompt( lr=config["lr"],  shot_num= args.shot_num, dataset_name = args.dataset_name, gnn_type = args.gnn_type, hid_dim = args.hid_dim, gln = args.num_layer, num_epoch=args.epochs, device=args.device, is_tda=args.tda, )
        
    pt.pretrain()

if args.tda:
    if args.dataset_name in ['Cora', 'CiteSeer', 'Cora_Text']:
   
        search_space = {
            "lr": tune.grid_search([1e-3, 2e-3, 3e-3, 4e-3, 5e-3, 6e-3, 7e-3, 8e-3, 9e-3,
                                    1e-2, 2e-2, 3e-2, 4e-2, 5e-2, 6e-2, 7e-2, 8e-2, 9e-2,
                                    1e-1]), # tune.loguniform(1e-3, 1e-1),
            "pos_thresh": tune.grid_search([0, 1, 2, 3]),# tune.randint(0, 1) , 
            "neg_thresh": tune.grid_search([70, 75, 80, 85, 90, 95]),# tune.randint(70, 96),
            #"neg_thresh": tune.grid_search([85, 90, 95])
        }
    
    if args.dataset_name in ['PubMed']:
        search_space = {
            "lr": tune.grid_search([1e-3, 2e-3, 3e-3, 4e-3, 5e-3, 6e-3, 7e-3, 8e-3, 9e-3,
                                    1e-2, 2e-2, 3e-2, 4e-2, 5e-2, 6e-2, 7e-2, 8e-2, 9e-2,
                                    1e-1]), 
            "pos_thresh": tune.grid_search([0]),
            "neg_thresh": tune.grid_search([70, 75, 80, 85, 90, 95]),
        }
    
    if args.dataset_name in ['Wisconsin', 'Texas', 'Cornell']:
        search_space = {
            "lr": tune.grid_search([1e-3, 2e-3, 3e-3, 4e-3, 5e-3, 6e-3, 7e-3, 8e-3, 9e-3,
                                    1e-2, 2e-2, 3e-2, 4e-2, 5e-2, 6e-2, 7e-2, 8e-2, 9e-2,
                                    1e-1]), 
            "pos_thresh": tune.grid_search([0, 1, 2, 3, 4, 5]),
            "neg_thresh": tune.grid_search([70, 75, 80, 85, 90, 95]),
        }

else:
    search_space = {
        "lr": tune.grid_search([ 1e-3, 2e-3, 3e-3, 4e-3, 5e-3, 6e-3, 7e-3, 8e-3, 9e-3,
                                1e-2, 2e-2, 3e-2, 4e-2, 5e-2, 6e-2, 7e-2, 8e-2, 9e-2,
                                1e-1])   
    }

asha_scheduler = tune.schedulers.ASHAScheduler(
    time_attr='training_iteration',
    max_t=100,
    grace_period=10,
    reduction_factor=3,
    brackets=1,
)


trainable_with_gpu = tune.with_resources(objective, {"gpu": 0.2})

# algo = BayesOptSearch()
# algo = OptunaSearch()
algo = HyperOptSearch()

# Limit the number of rows.

reporter = CLIReporter(max_progress_rows=10)
# Add a custom metric column, in addition to the default metrics.
# Note that this must be a metric that is returned in your training results.
reporter.add_metric_column("acc_1_shot")
reporter.add_metric_column("acc_5_shot")
reporter.add_metric_column("acc_10_shot")
reporter.add_metric_column("std_1_shot")
reporter.add_metric_column("std_5_shot")
reporter.add_metric_column("std_10_shot")


if args.tda:
    tuner = tune.Tuner(
        trainable_with_gpu,
        param_space=search_space,
        run_config=RunConfig(progress_reporter=reporter),
        tune_config=tune.TuneConfig(
            scheduler=asha_scheduler,
            metric="acc_1_shot",
            mode="max",
        )
    )
else:
    tuner = tune.Tuner(
        trainable_with_gpu,
        param_space=search_space,
        run_config=RunConfig(progress_reporter=reporter),
        tune_config=tune.TuneConfig(
            scheduler=asha_scheduler,
            metric="acc_1_shot",
            mode="max",
        )
    )



results = tuner.fit()
print("*** Final Best Result:", results.get_best_result(metric="acc_1_shot", mode="max").config)

ray.shutdown()


