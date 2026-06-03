import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import csv
import hashlib
import nni
import time
import json
import argparse
import warnings
import numpy as np
import torch
import torch.optim as optim
import pandas as pd
from datetime import datetime

from utils import *
from models import *
from dataloader import *
from train_and_eval import *

warnings.filterwarnings("ignore", category=Warning)

# Try to detect CUDA availability, fallback to CPU if there are library issues
try:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        # Test if CUDA actually works
        torch.zeros(1).to(device)
        print(f"Using device: {device} ({torch.cuda.get_device_name(0)})")
    else:
        print(f"Using device: {device}")
except Exception as e:
    print(f"CUDA initialization failed: {e}")
    print("Falling back to CPU")
    device = torch.device('cpu')


def get_test_idx(indices, exp_setting):
    if exp_setting == 'tran':
        return indices[2]
    return indices[4]


def get_valid_transfer_agreement(out_s, out_t, labels, idx_test, num_classes):
    idx_test = idx_test.to(labels.device)
    student_pred = out_s.argmax(dim=1)
    teacher_pred = out_t.argmax(dim=1)
    agreement = {}

    for label in range(num_classes):
        label_idx = idx_test[labels[idx_test] == label]
        teacher_correct_idx = label_idx[teacher_pred[label_idx] == labels[label_idx]]
        if teacher_correct_idx.numel() == 0:
            agreement[label] = None
        else:
            agreement[label] = student_pred[teacher_correct_idx].eq(teacher_pred[teacher_correct_idx]).float().mean().item()

    return agreement


def get_transfer_gap(valid_transfer_agreement):
    values = [value for value in valid_transfer_agreement.values() if value is not None]
    if len(values) == 0:
        return None
    return max(values) - min(values)


def average_valid_transfer_agreement(agreements):
    valid_agreements = [agreement for agreement in agreements if agreement is not None]
    if len(valid_agreements) == 0:
        return None

    averages = {}
    for label in valid_agreements[0]:
        values = [agreement[label] for agreement in valid_agreements if agreement[label] is not None]
        averages[label] = float(np.mean(values)) if len(values) > 0 else None

    return averages


def average_transfer_gap(transfer_gaps):
    values = [gap for gap in transfer_gaps if gap is not None]
    if len(values) == 0:
        return None
    return float(np.mean(values))


def format_valid_transfer_agreement(agreement):
    if agreement is None:
        return 'N/A'
    return {label: ('N/A' if value is None else '{:.4f}'.format(value)) for label, value in agreement.items()}


def format_transfer_gap(transfer_gap):
    return 'N/A' if transfer_gap is None else '{:.4f}'.format(transfer_gap)


def summarize_values(values):
    valid_values = [value for value in values if value is not None]
    if len(valid_values) == 0:
        return None, None
    return float(np.mean(valid_values)), float(np.std(valid_values))


def format_mean_std(values):
    mean, std = summarize_values(values)
    if mean is None:
        return 'N/A'
    return '{:.4f} +/- {:.4f}'.format(mean, std)


def format_run_values(values):
    return '[' + ', '.join('N/A' if value is None else '{:.4f}'.format(value) for value in values) + ']'


def print_metric_row(name, values):
    print('{:<44} {:<20} {}'.format(name, format_mean_std(values), format_run_values(values)))


def print_final_results(param, teacher_accuracies, student_accuracies, agreements, transfer_gaps):
    run_count = len(student_accuracies)
    setting = 'Transductive' if param['exp_setting'] == 'tran' else 'Inductive'
    separator = '=' * 112

    print('\n' + separator)
    print('FINAL RESULTS OVER {} RUN{}'.format(run_count, '' if run_count == 1 else 'S'))
    print('Dataset: {} | Setting: {} | Model: {} -> {}'.format(
        param['dataset'], setting, param['teacher'], param['student']
    ))
    print('-' * 112)
    print('{:<44} {:<20} {}'.format('Metric', 'Mean +/- Std', 'Values by run'))
    print('-' * 112)
    print_metric_row('Teacher test accuracy @ best validation', teacher_accuracies)
    print_metric_row('Student test accuracy @ best validation', student_accuracies)
    if len(transfer_gaps) > 0:
        print_metric_row('Equation 6 - Transfer Gap (lower is better)', transfer_gaps)

    if len(agreements) > 0:
        print('-' * 112)
        print('Equation 5 - Teacher Correct Agreement by Class (higher is better)')
        print('{:<44} {:<20} {}'.format('Class', 'Mean +/- Std', 'Values by run'))
        print('-' * 112)
        for label in sorted(agreements[0]):
            values = [agreement[label] for agreement in agreements]
            print_metric_row('Class {}'.format(label), values)
    print(separator + '\n')


def report_valid_transfer_metrics(out_s, out_t, labels, indices, exp_setting, num_classes):
    valid_transfer_agreement = get_valid_transfer_agreement(
        out_s,
        out_t,
        labels,
        get_test_idx(indices, exp_setting),
        num_classes,
    )
    transfer_gap = get_transfer_gap(valid_transfer_agreement)

    print('\nSelected Student Checkpoint Transfer Metrics')
    print('Equation 5 - Teacher Correct Agreement: {}'.format(
        ' | '.join('Class {}={}'.format(label, value) for label, value in format_valid_transfer_agreement(valid_transfer_agreement).items())
    ))
    print('Equation 6 - Transfer Gap: {}'.format(format_transfer_gap(transfer_gap)))

    return valid_transfer_agreement, transfer_gap


def get_teacher_cache_path(output_dir, param):
    cache_keys = [
        'dataset', 'teacher', 'exp_setting', 'split_rate', 'num_layers',
        'hidden_dim', 'dropout_t', 'weight_decay', 'max_epoch', 'seed',
        'norm_type',
    ]
    signature_data = {key: param[key] for key in cache_keys}
    signature = hashlib.sha256(
        json.dumps(signature_data, sort_keys=True).encode('utf-8')
    ).hexdigest()[:12]
    return output_dir.joinpath("fixed_teacher_krd_{}.pt".format(signature))


def initialize_krd_reliability(param, model_t, g, feats, indices):
    KD_model = Com_KD_Prob(param)
    if param['exp_setting'] == 'tran':
        KD_model.initialization(model_t, g, feats)
    else:
        KD_model.initialization(model_t, g.subgraph(indices[3]), feats[indices[3]])
    return KD_model


def train_or_load_fixed_teacher(param, output_dir, g, feats, labels, indices, criterion_l, evaluator):
    cache_enabled = bool(param.get('ted_cache_teacher', 0))
    cache_path = get_teacher_cache_path(output_dir, param)

    if cache_enabled and cache_path.exists():
        try:
            cache = torch.load(cache_path, map_location='cpu', weights_only=True)
        except TypeError:
            cache = torch.load(cache_path, map_location='cpu')
        KD_model = Com_KD_Prob(param)
        KD_model.delta_entropy = cache['delta_entropy'].numpy()
        print("Loaded fixed teacher/KRD reliability cache: {}".format(cache_path.name))
        return cache['out_t'].to(device), float(cache['test_teacher']), KD_model

    model_t = Model(param, model_type='teacher').to(device)
    optimizer_t = optim.Adam(model_t.parameters(), lr=float(1e-2), weight_decay=float(param["weight_decay"]))
    out_t, _, test_teacher, _, _ = train_teacher(
        param, model_t, g, feats, labels, indices, criterion_l, evaluator, optimizer_t
    )
    KD_model = initialize_krd_reliability(param, model_t, g, feats, indices)

    if cache_enabled:
        torch.save(
            {
                'out_t': out_t.detach().cpu(),
                'test_teacher': float(test_teacher),
                'delta_entropy': torch.as_tensor(KD_model.delta_entropy),
            },
            cache_path,
        )
        print("Created fixed teacher/KRD reliability cache: {}".format(cache_path.name))

    return out_t, test_teacher, KD_model


def run_grid_search():
    """
    Perform grid search over ted_gamma values.
    Runs 5 seeds per gamma value and calculates mean±std.
    Saves results to an Excel file.
    """
    gamma_values = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.5]
    
    # Save original seed - use same seeds for all gamma values
    original_seed = param['seed']
    
    results = []
    
    print("\n" + "="*80)
    print("GRID SEARCH MODE: Testing ted_gamma values")
    print(f"Dataset: {param['dataset']}, Teacher: {param['teacher']}, Setting: {param['exp_setting']}")
    print(f"Gamma values to test: {gamma_values}")
    print(f"Seeds for each gamma: {[original_seed + i for i in range(5)]}")
    print("="*80 + "\n")
    
    for idx, gamma in enumerate(gamma_values, 1):
        param['ted_gamma'] = gamma
        
        print("\n" + "#"*80)
        print(f"# TESTING GAMMA {idx}/{len(gamma_values)}: ted_gamma = {gamma}")
        print("#"*80 + "\n")
        
        # Run 5 times with same seeds across all gammas
        test_teacher_list = []
        test_val_list = []
        transfer_gap_list = []
        
        for run in range(5):
            param['seed'] = original_seed + run
            print(f"\n[Gamma={gamma}] Run {run+1}/5 (seed={param['seed']})")
            print("-" * 60)
            
            set_seed(param['seed'])
            test_teacher, test_acc, test_val, test_best, valid_transfer_agreement, transfer_gap = main()
            
            test_teacher_list.append(test_teacher)
            test_val_list.append(test_val)
            if transfer_gap is not None:
                transfer_gap_list.append(transfer_gap)
            
            gap_str = f"{transfer_gap:.4f}" if transfer_gap is not None else "N/A"
            print(f"[Gamma={gamma}] Run {run+1}/5 completed: Teacher={test_teacher:.4f}, Student={test_val:.4f}, Gap={gap_str}")
        
        # Calculate mean and std
        teacher_mean = float(np.mean(test_teacher_list))
        teacher_std = float(np.std(test_teacher_list))
        student_mean = float(np.mean(test_val_list))
        student_std = float(np.std(test_val_list))
        gap_mean = float(np.mean(transfer_gap_list)) if len(transfer_gap_list) > 0 else None
        gap_std = float(np.std(transfer_gap_list)) if len(transfer_gap_list) > 0 else None
        
        results.append({
            'ted_gamma': gamma,
            'teacher_accuracy_mean': teacher_mean,
            'teacher_accuracy_std': teacher_std,
            'student_accuracy_mean': student_mean,
            'student_accuracy_std': student_std,
            'transfer_gap_mean': gap_mean if gap_mean is not None else 'N/A',
            'transfer_gap_std': gap_std if gap_std is not None else 'N/A'
        })
        
        print(f"\n{'='*80}")
        print(f"[GAMMA={gamma}] SUMMARY (5 runs):")
        print(f"  Teacher Accuracy: {teacher_mean:.4f} ± {teacher_std:.4f}")
        print(f"  Student Accuracy: {student_mean:.4f} ± {student_std:.4f}")
        if gap_mean is not None:
            print(f"  Transfer Gap:     {gap_mean:.4f} ± {gap_std:.4f}")
        print(f"{'='*80}\n")
    
    # Create DataFrame and save to Excel
    df = pd.DataFrame(results)
    
    # Create filename with dataset name
    filename = f"{param['dataset']}.xlsx"
    output_dir = f"../outputs/grid_search"
    output_path = f"{output_dir}/{filename}"
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Save to Excel
    df.to_excel(output_path, index=False)
    
    print(f"\n" + "="*80)
    print(f"GRID SEARCH COMPLETE!")
    print(f"Results saved to: {output_path}")
    print(f"="*80 + "\n")
    
    # Print summary table
    print("\nSummary of All Results:")
    print(df.to_string(index=False))
    
    # Find best gamma
    best_idx = df['student_accuracy_mean'].idxmax()
    best_gamma = df.loc[best_idx, 'ted_gamma']
    best_accuracy = df.loc[best_idx, 'student_accuracy_mean']
    print(f"\n\nBest ted_gamma: {best_gamma} with student accuracy: {best_accuracy:.4f}")


def main():

    g, labels, idx_train, idx_val, idx_test = load_data(param['dataset'], seed=param['seed'])
    feats = g.ndata["feat"].to(device)
    labels = labels.to(device)
    param['feat_dim'] = g.ndata["feat"].shape[1]
    param['label_dim'] = labels.int().max().item() + 1

    if param['exp_setting'] == "tran":
        output_dir = Path.cwd().joinpath("../outputs", "transductive", param['dataset'], f"{param['teacher']}_{param['student']}", f"seed_{param['seed']}")
        indices = (idx_train, idx_val, idx_test)
    elif param['exp_setting'] == "ind":
        output_dir = Path.cwd().joinpath("../outputs", "inductive", param['dataset'], f"{param['teacher']}_{param['student']}", f"seed_{param['seed']}")
        indices = graph_split(idx_train, idx_val, idx_test, labels, param)
    else:
        raise ValueError(f"Unknown experiment setting! {param['exp_setting']}")
    check_writable(output_dir, overwrite=False)


    criterion_l = torch.nn.NLLLoss()
    criterion_t = torch.nn.KLDivLoss(reduction="batchmean", log_target=True)
    evaluator = get_evaluator(param["dataset"])


    if param['ablation_mode'] == 0:

        out_t, test_teacher, KD_model = train_or_load_fixed_teacher(
            param, output_dir, g, feats, labels, indices, criterion_l, evaluator
        )

        if param.get('ted_reproducible', 0):
            set_seed(param['seed'])
            print("Reset student RNG to seed {} after fixed teacher setup.".format(param['seed']))
        model_s = Model(param, model_type='student').to(device)
        optimizer_s = optim.Adam(model_s.parameters(), lr=float(param["learning_rate"]), weight_decay=float(param["weight_decay"]))
        out_s, test_acc, test_val, test_best, _ = train_student(param, model_s, g, feats, labels, out_t, indices, criterion_l, criterion_t, evaluator, optimizer_s, KD_model)
        valid_transfer_agreement, transfer_gap = report_valid_transfer_metrics(out_s, out_t, labels, indices, param['exp_setting'], param['label_dim'])
        
        return test_teacher, test_acc, test_val, test_best, valid_transfer_agreement, transfer_gap


    elif param['ablation_mode'] == 1:

        model_t = Model(param, model_type='teacher').to(device)
        optimizer_t = optim.Adam(model_t.parameters(), lr=float(1e-2), weight_decay=float(param["weight_decay"]))
        out_t, test_acc, test_val, test_best, state_t = train_teacher(param, model_t, g, feats, labels, indices, criterion_l, evaluator, optimizer_t)

        np.savez(output_dir.joinpath("out_teacher"), out_t.detach().cpu().numpy())
        torch.save(state_t, output_dir.joinpath("model_teacher"))

        return test_val, test_acc, test_val, test_best, None, None


    elif param['ablation_mode'] == 2:

        out_t = load_out_t(output_dir).to(device)
        model_t = Model(param, model_type='teacher').to(device)
        state_t = torch.load(output_dir.joinpath("model_teacher"))
        model_t.load_state_dict(state_t)

        KD_model = Com_KD_Prob(param)
        if param['exp_setting'] == 'tran':
            KD_model.initialization(model_t, g, feats)
            test_teacher = evaluator(out_t[indices[2]].log_softmax(dim=1), labels[indices[2]])
        else:
            KD_model.initialization(model_t, g.subgraph(indices[3]), feats[indices[3]])
            test_teacher = evaluator(out_t[indices[4]].log_softmax(dim=1), labels[indices[4]])
        
        model_s = Model(param, model_type='student').to(device)
        optimizer_s = optim.Adam(model_s.parameters(), lr=float(param["learning_rate"]), weight_decay=float(param["weight_decay"]))
        out_s, test_acc, test_val, test_best, state_s = train_student(param, model_s, g, feats, labels, out_t, indices, criterion_l, criterion_t, evaluator, optimizer_s, KD_model)  
        valid_transfer_agreement, transfer_gap = report_valid_transfer_metrics(out_s, out_t, labels, indices, param['exp_setting'], param['label_dim'])

        np.savez(output_dir.joinpath("out_student"), out_s.detach().cpu().numpy())
        torch.save(state_s, output_dir.joinpath("model_student"))

        return test_teacher, test_acc, test_val, test_best, valid_transfer_agreement, transfer_gap


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PyTorch DGL implementation")
    parser.add_argument("--dataset", type=str, default="cora")
    parser.add_argument("--teacher", type=str, default="GCN")
    parser.add_argument("--student", type=str, default="MLP")
    parser.add_argument("--exp_setting", type=int, default=0)
    parser.add_argument("--split_rate", type=float, default=0.1)

    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--dropout_t", type=float, default=0.8)
    parser.add_argument("--dropout_s", type=float, default=0.6)

    parser.add_argument("--lamb", type=float,default=0.0)
    parser.add_argument("--tau", type=float,default=1.0)
    parser.add_argument("--init_power", type=float,default=1.0)
    parser.add_argument("--momentum", type=float,default=0.9)
    parser.add_argument("--bins_num", type=float,default=50)

    parser.add_argument("--learning_rate", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=0.0005)
    parser.add_argument("--max_epoch", type=int, default=500)
    
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_mode", type=int, default=0)
    parser.add_argument("--data_mode", type=int, default=0)
    parser.add_argument("--ablation_mode", type=int, default=0)
    parser.add_argument("--grid_search", action="store_true", help="Enable grid search over ted_gamma values")

    args = parser.parse_args()
    param = args.__dict__
    param.update(nni.get_next_parameter())

    if param['data_mode'] == 0:
        param['dataset'] = 'cora'
    if param['data_mode'] == 1:
        param['dataset'] = 'citeseer'
    if param['data_mode'] == 2:
        param['dataset'] = 'pubmed'
    if param['data_mode'] == 3:
        param['dataset'] = 'coauthor-cs'
    if param['data_mode'] == 4:
        param['dataset'] = 'coauthor-phy'
    if param['data_mode'] == 5:
        param['dataset'] = 'amazon-photo'
    if param['data_mode'] == 6:
        param['dataset'] = 'amazon-com'
    if param['data_mode'] == 7:
        param['dataset'] = 'ogbn-arxiv'

    if param['data_mode'] == 7:
        param['norm_type'] = 'batch'
    else:
        param['norm_type'] = 'none'
    if param['exp_setting'] == 0:
        param['exp_setting'] = 'tran'
    else:
        param['exp_setting'] = 'ind'

    if os.path.exists("../param/best_parameters.json"):
        # Save grid_search flag before loading best parameters
        grid_search_mode = param.get('grid_search', False)
        param = json.loads(open("../param/best_parameters.json", 'r').read())[param['dataset']][param['exp_setting']][param['teacher']]
        # Restore grid_search flag
        param['grid_search'] = grid_search_mode

    # Grid search mode
    if param.get('grid_search', False):
        run_grid_search()
        exit(0)

    if param['save_mode'] == 0:
        set_seed(param['seed'])
        test_teacher, test_acc, test_val, test_best, valid_transfer_agreement, transfer_gap = main()
        if valid_transfer_agreement is not None:
            avg_valid_transfer_agreement = average_valid_transfer_agreement([valid_transfer_agreement])
            avg_transfer_gap = average_transfer_gap([transfer_gap])
        print_final_results(
            param,
            [test_teacher],
            [test_val],
            [] if valid_transfer_agreement is None else [valid_transfer_agreement],
            [] if transfer_gap is None else [transfer_gap],
        )
        nni.report_final_result(test_val)

    else:
        test_acc_list = []
        test_val_list = []
        test_best_list = []
        test_teacher_list = []
        valid_transfer_agreement_list = []
        transfer_gap_list = []

        for seed in range(5):
            param['seed'] += seed
            set_seed(param['seed'])
            test_teacher, test_acc, test_val, test_best, valid_transfer_agreement, transfer_gap = main()
            
            test_acc_list.append(test_acc)
            test_val_list.append(test_val)
            test_best_list.append(test_best)
            test_teacher_list.append(test_teacher)
            if valid_transfer_agreement is not None:
                valid_transfer_agreement_list.append(valid_transfer_agreement)
                transfer_gap_list.append(transfer_gap)
            nni.report_intermediate_result(test_val)

        if len(valid_transfer_agreement_list) > 0:
            avg_valid_transfer_agreement = average_valid_transfer_agreement(valid_transfer_agreement_list)
            avg_transfer_gap = average_transfer_gap(transfer_gap_list)

        mean_student_accuracy = float(np.mean(test_val_list))
        print_final_results(
            param,
            test_teacher_list,
            test_val_list,
            valid_transfer_agreement_list,
            transfer_gap_list,
        )

        nni.report_final_result(mean_student_accuracy)

    outFile = open('../PerformMetrics.csv','a+', newline='')
    writer = csv.writer(outFile, dialect='excel')
    results = [time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())]
    for v, k in param.items():
        results.append(k)
    
    if param['save_mode'] == 0:
        results.append(str(test_acc))
        results.append(str(test_val))
        results.append(str(test_best))
        results.append(str(test_teacher))
        if valid_transfer_agreement is not None:
            results.append(json.dumps(valid_transfer_agreement))
            results.append(str(transfer_gap))
            results.append(json.dumps(avg_valid_transfer_agreement))
            results.append(str(avg_transfer_gap))

    else:  
        results.append(str(test_acc_list))
        results.append(str(test_val_list))
        results.append(str(test_best_list))
        results.append(str(test_teacher_list))
        results.append(str(np.mean(test_acc_list)))
        results.append(str(np.mean(test_val_list)))
        results.append(str(np.mean(test_best_list)))
        results.append(str(np.mean(test_teacher_list)))
        results.append(str(np.std(test_acc_list)))
        results.append(str(np.std(test_val_list)))
        results.append(str(np.std(test_best_list)))
        results.append(str(np.std(test_teacher_list)))
        if len(valid_transfer_agreement_list) > 0:
            results.append(json.dumps(valid_transfer_agreement_list))
            results.append(json.dumps(transfer_gap_list))
            results.append(json.dumps(avg_valid_transfer_agreement))
            results.append(str(avg_transfer_gap))
    writer.writerow(results)
