import os 
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"


from prompt_graph.pretrain import Edgepred_GPPT, Edgepred_Gprompt, GraphCL, GraphCLPY
# GraphCL, SimGRACE, NodePrePrompt, GraphPrePrompt, DGI, GraphMAE
from prompt_graph.utils import seed_everything
from prompt_graph.utils import get_args

import torch
import ray#
from ray import train, tune
# from ray.tune.search.bayesopt import BayesOptSearch
# from ray.tune.search.optuna import OptunaSearch
from ray.tune.search.hyperopt import HyperOptSearch
from ray.train import RunConfig
from ray.tune import CLIReporter



ray.shutdown()
context = ray.init(_temp_dir="/home/pliang/ray_temp")

args = get_args()
seed_everything(args.seed)


def objective(config):
    if args.task == 'GCLPY':
        if args.tda:
            pt = GraphCLPY(
                lr=config["lr"], # args.lr,
                pos_thresh=config["pos_thresh"],
                neg_thresh=config["neg_thresh"],
                shot_num= args.shot_num,
                dataset_name = args.dataset_name,
                gnn_type = args.gnn_type,
                hid_dim = args.hid_dim,
                gln = args.num_layer,
                num_epoch=args.epochs,
                device=args.device,
                is_tda=args.tda,
                )
    if args.task == 'GCL':
        if args.tda:
            pt = GraphCL(
                lr=config["lr"], # args.lr,
                pos_thresh=config["pos_thresh"],
                neg_thresh=config["neg_thresh"],
                shot_num= args.shot_num,
                dataset_name = args.dataset_name,
                gnn_type = args.gnn_type,
                hid_dim = args.hid_dim,
                gln = args.num_layer,
                num_epoch=args.epochs,
                device=args.device,
                is_tda=args.tda,
                )
        else:
            pt = GraphCL(
                lr=config["lr"], # args.lr,
                shot_num= args.shot_num,
                dataset_name = args.dataset_name,
                gnn_type = args.gnn_type,
                hid_dim = args.hid_dim,
                gln = args.num_layer,
                num_epoch=args.epochs,
                device=args.device,
                is_tda=args.tda,
                )
            
    if args.task == 'Edgepred_GPPT':
        if args.tda:
            pt = Edgepred_GPPT(
                lr=config["lr"], # args.lr,
                pos_thresh=config["pos_thresh"],
                neg_thresh=config["neg_thresh"],
                shot_num= args.shot_num,
                dataset_name = args.dataset_name,
                gnn_type = args.gnn_type,
                hid_dim = args.hid_dim,
                gln = args.num_layer,
                num_epoch=args.epochs,
                device=args.device,
                is_tda=args.tda,
                )
        else:
            pt = Edgepred_GPPT(
                lr=config["lr"], # args.lr,
                shot_num= args.shot_num,
                dataset_name = args.dataset_name,
                gnn_type = args.gnn_type,
                hid_dim = args.hid_dim,
                gln = args.num_layer,
                num_epoch=args.epochs,
                device=args.device,
                is_tda=args.tda,
                )
            
    if args.task == 'Edgepred_Gprompt':
        if args.tda:
            pt = Edgepred_Gprompt(
                lr = config["lr"], 
                shot_num = args.shot_num, 
                dataset_name = args.dataset_name,
                gnn_type = args.gnn_type, 
                hid_dim = args.hid_dim, 
                gln = args.num_layer, 
                num_epoch = args.epochs, 
                device = args.device, 
                is_tda = args.tda, 
                pos_thresh = config["pos_thresh"], 
                neg_thresh = config["neg_thresh"])
        else:
            pt = Edgepred_Gprompt(
                lr = config["lr"], 
                shot_num = args.shot_num, 
                dataset_name = args.dataset_name,
                gnn_type = args.gnn_type, 
                hid_dim = args.hid_dim, 
                gln = args.num_layer, 
                num_epoch = args.epochs, 
                device = args.device, 
                is_tda = args.tda)
    
    pt.pretrain()


if args.tda:
    search_space = {
        "lr": tune.grid_search([1e-3, 2e-3, 3e-3, 4e-3, 5e-3, 6e-3, 7e-3, 8e-3, 9e-3,
                                 1e-2, 2e-2, 3e-2, 4e-2, 5e-2, 6e-2, 7e-2, 8e-2, 9e-2,
                                 1e-1]), # tune.loguniform(1e-3, 1e-1),
        "pos_thresh": tune.grid_search([1]),# tune.randint(0, 1) , 
        "neg_thresh": tune.grid_search([80, 85, 90, 95]),# tune.randint(70, 96),
        #"neg_thresh": tune.grid_search([85, 90, 95])

    }

    #search_space = {
    #    "lr": tune.grid_search([2e-3]), 
    #    "pos_thresh": tune.grid_search([1]),
    #    "neg_thresh": tune.grid_search([90]),
    #}
else:
    search_space = {
        #"lr": tune.grid_search([1e-3])
        "lr": tune.grid_search([1e-3, 2e-3, 3e-3, 4e-3, 5e-3, 6e-3, 7e-3, 8e-3, 9e-3,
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

trainable_with_gpu = tune.with_resources(objective, {"gpu": .5})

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


# python pre_train.py --task Edgepred_Gprompt --dataset_name 'Cora' --gnn_type 'GCN' --device 1 --tda 
