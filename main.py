import gc
import math
import operator
import random
import time
import os
from argparse import ArgumentParser
from collections import defaultdict
from functools import wraps
from pathlib import Path
from random import sample
import numpy as np
import pandas as pd
import pytorch_warmup as warmup
import torch
from model import MT_DNN
from task import Task, define_dataset_config, define_tasks_config
from torch import optim
from tqdm import tqdm
from utils import stream_redirect_tqdm
from sklearn.metrics import confusion_matrix, classification_report
device_count = torch.cuda.device_count()

def seed_everything(seed=2021):
    print(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ['PYTHONHASHSEED'] = str(seed)
if torch.cuda.is_available():
    print('Running on GPU')
    print('device_count: ', device_count)
    device = torch.device('cuda')
else:
    device = torch.device('cpu')
    print('Running on CPU')

def get_parameter_number(model):
    total_num = sum((p.numel() for p in model.parameters()))
    trainable_num = sum((p.numel() for p in model.parameters() if p.requires_grad))
    return {'Total parameters': total_num, 'Trainable parameters': trainable_num}

def split_n(chunk_length, sequence):
    if type(sequence) == dict:
        key_splits = {}
        for key, subseq in sequence.items():
            key_splits[key] = split_n(chunk_length, subseq)
        splits_count = len(next(iter(key_splits.values())))
        splits = []
        for i in range(splits_count):
            s = {}
            for key, subseq in key_splits.items():
                s[key] = subseq[i]
            splits.append(s)
        return splits
    else:
        splits = []
        splits_count = math.ceil(len(sequence) / chunk_length)
        for i in range(splits_count):
            splits.append(sequence[i * chunk_length:min(len(sequence), (i + 1) * chunk_length)])
        return splits

def retry_with_batchsize_halving(train_task=None):

    def inner(train_fn):

        @wraps(train_fn)
        def wrapper(*args, **kwargs):
            retry = True
            task = train_task or kwargs.get('task')
            input_data = kwargs['input_data']
            batch_size = len(input_data)
            label = kwargs.get('label', [0] * batch_size)
            optimizer = kwargs['optimizer']
            while retry and batch_size > 0:
                microbatches = split_n(batch_size, input_data)
                microlabels = split_n(batch_size, label)
                for microbatch, microlabel in zip(microbatches, microlabels):
                    try:
                        new_kwargs = dict(kwargs, input_data=microbatch, label=microlabel)
                        train_fn(*args, **new_kwargs)
                    except RuntimeError as e:
                        print(f'{e} Error in current task {task} with batch size {batch_size}. Retrying...')
                        batch_size //= 2
                        optimizer.zero_grad(set_to_none=True)
                        break
                    finally:
                        gc.collect()
                        torch.cuda.empty_cache()
                else:
                    retry = False
            if retry:
                print(f'Skipping {task} batch... (size: {batch_size})')
        return wrapper
    return inner

@retry_with_batchsize_halving()
def train_minibatch(input_data, task, task_weight, label, model, pos=None, log_scale_flag=False, log_scale_flag2=False, **kwargs):
    output, loss = model(input_data, label, task, pos=pos)[:2]
    if task_weight is not None:
        loss = loss * task_weight
    if log_scale_flag:
        loss = torch.log(loss)
    train_losses[task.name].append(loss.item())
    loss.backward()
    adv_trainer, at_rate, at_method = (kwargs['adv_trainer'], kwargs['at_rate'], kwargs['at_method'])
    if at_rate > 0:
        at_flag = random.uniform(0, 1) <= at_rate
        if at_flag:
            print('# at_flag: ', at_flag)
            if at_method == 'fgm':
                adv_trainer.backup_grad()
                adv_trainer.attack()
                model.zero_grad()
                output_at, loss_at = model(input_data, label, task, pos=pos)[:2]
                if task_weight is not None:
                    loss_at = loss_at * task_weight
                if log_scale_flag2:
                    loss_at = torch.log(loss_at)
                loss_at.backward()
                adv_trainer.restore_grad()
                adv_trainer.restore()
    del output

def main():
    parser = ArgumentParser()
    parser.add_argument('--status', type=str, default='train', choices=['train', 'test'])
    parser.add_argument('--from_checkpoint', type=str, default=None)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--fine_tune_task', type=Task, nargs='+', default=list([Task.tweeteval_emotion, Task.emobank]), choices=list(Task), required=False, help="emobank, claire, glue_sts_b, isear_v3, oos, list(['tweeteval_offensive','tweeteval_hate'])")
    parser.add_argument('--dataset_percentage', type=float, default=1.0)
    parser.add_argument('--optimizer_name', default='Adamax', type=str, help='Adam, Adamax, AdamW')
    parser.add_argument('--lr', type=float, default=5e-05, help='lr: 5e-5, 1e-5')
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--warmup_ratio', type=float, default=0.1, help='warmup_ratio: 0.1, 0.06')
    parser.add_argument('--bs', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--max_length', type=int, default=128)
    parser.add_argument('--pretrained_model_path', type=str, default='roberta-base', help='roberta-base')
    parser.add_argument('--output_dir', type=str, default='./outputs/demo-v7-s2/')
    parser.add_argument('--task_weight_flag3', action='store_true', default=False, help='flag2 of task weight')
    parser.add_argument('--task_uncertainty_weight', type=float, default=0, help='task_weight_flag2 is True and task_uncertainty_weight>0')
    parser.add_argument('--task_uncertainty_weight2', type=float, default=0, help='task_weight_flag2 is True and task_uncertainty_weight>0')
    parser.add_argument('--scl_t', type=float, default=0.0)
    parser.add_argument('--var_weight', type=float, default=0.0)
    parser.add_argument('--patience', type=int, default=3, help='early stop')
    parser.add_argument('--infonce_weight', type=float, default=0.0, help='infonce_weight 0.05')
    parser.add_argument('--mine_weight', type=float, default=0.0, help='mine_weight 0.05')
    parser.add_argument('--at_method', default='fgm', type=str, choices=['fgm'])
    parser.add_argument('--at_epsilon', type=float, default=1, help='at_epsilon 1/5')
    parser.add_argument('--at_rate', default=0.0, type=float, help='for a fraction of iterations, do at training;')
    parser.add_argument('--at_emb_names', default='word_embedding,encoder.layer.0', type=str, help='(1) word_embedding; (2) encoder.layer.0')
    parser.add_argument('--mine_latent_dim', type=int, default=64, help='64/128')
    parser.add_argument('--task_type', type=str, default='multi', help='cls, res, multi')
    parser.add_argument('--save_model_flag', action='store_true', default=False, help='flag of save model checkpoint')
    parser.add_argument('--save_epoch_model_flag', action='store_true', default=False, help='flag of save model checkpoint per epoch')
    parser.add_argument('--batch_sampling_flag', action='store_true', default=False, help='flag of sampling batch data')
    parser.add_argument('--val_by_ce_flag', action='store_true', default=False, help='flag of val_by_ce')
    parser.add_argument('--log_scale_flag', action='store_true', default=False, help='log_scale_flag baseline: scale-invariant weighting')
    parser.add_argument('--log_scale_flag2', action='store_true', default=False, help='log_scale_flag baseline: scale-invariant weighting')
    parser.add_argument('--mine_merge_flag', action='store_true', default=False, help='mine_merge_flag')
    args = parser.parse_args()
    print(args)
    seed_everything(args.seed)
    num_epochs = args.epochs
    datasets_config = define_dataset_config(fine_tune_task=args.fine_tune_task, batch_size=args.bs, pair_flag=False)
    tasks_config = define_tasks_config(datasets_config, dataset_percentage=args.dataset_percentage, seed=args.seed)
    task_actions = []
    task2num = {}
    for task in iter(Task):
        if task not in datasets_config.keys():
            continue
        train_loader = tasks_config[task]['train_loader']
        task_actions.extend([task] * len(train_loader))
        task2num[task.name] = len(train_loader)
    task2weight = None
    print('task2num: ', task2num)
    print('task2weight: ', task2weight)

    model = MT_DNN(pretrained_model_path=args.pretrained_model_path, tasks_config=tasks_config, max_length=args.max_length, dropout=args.dropout, cl_temperature=args.scl_t, var_weight=args.var_weight, mine_latent_dim=args.mine_latent_dim, task_weight_flag3=args.task_weight_flag3, task_uncertainty_weight=args.task_uncertainty_weight, task_uncertainty_weight2=args.task_uncertainty_weight2, infonce_weight=args.infonce_weight, mine_weight=args.mine_weight, mine_merge_flag=args.mine_merge_flag, from_checkpoint=args.from_checkpoint)
    model.to(device)
    print(get_parameter_number(model))
    params_opt = filter(lambda p: p.requires_grad, model.parameters())
    if args.optimizer_name == 'Adamax':
        optimizer = optim.Adamax(params=params_opt, lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer_name == 'AdamW':
        optimizer = optim.AdamW(params=params_opt, lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = optim.Adam(params=params_opt, lr=args.lr, weight_decay=args.weight_decay)
    at_method = args.at_method
    at_rate = args.at_rate
    at_epsilon = args.at_epsilon
    emb_names = args.at_emb_names
    adv_trainer = None
    if at_rate > 0:
        from at_training import FGM
        if at_method == 'fgm':
            adv_trainer = FGM(model, epsilon=at_epsilon, emb_names=emb_names.split(','))
        else:
            raise ValueError('un-supported adversarial training method: {} !!!'.format(args.at_method))
    initial_epoch = 0
    training_start = int(time.time())
    if args.from_checkpoint:
        print('Loading from checkpoint')
        # checkpoint = torch.load(args.from_checkpoint, map_location='cpu')
        checkpoint = torch.load(args.from_checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        if args.status == "train":
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        initial_epoch = checkpoint['epoch'] + 1
        training_start = checkpoint['training_start']
        warmup_scheduler = None
        lr_scheduler = None
    else:
        print('Starting training from scratch')
        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 1.0)
        warmup_scheduler = warmup.LinearWarmup(optimizer, warmup_period=max(1, int(sum(task2num.values()) * num_epochs * args.warmup_ratio)))
    if args.from_checkpoint:
        num_epochs += initial_epoch - 1
    print(f'------------------ training-start:  {training_start} --------------------------)')
    if args.from_checkpoint and args.status == 'test':
        model.mine_weight = 0.0
        results_folder = Path(f"{args.output_dir.rstrip('/')}_{training_start}/test")
        if not results_folder.exists():
            results_folder.mkdir(parents=True, exist_ok=True)
        with stream_redirect_tqdm() as orig_stdout:
            evaluate_task(model, checkpoint['epoch'], tasks_config, datasets_config, results_folder, orig_stdout, eval_loader='test_loader')
        print('test is finished| done')
        exit(0)
    loss_pre = None
    patience = 0
    for epoch in range(initial_epoch, num_epochs):
        print('epoch: ', epoch)
        if args.batch_sampling_flag:
            tasks_config = define_tasks_config(datasets_config, dataset_percentage=args.dataset_percentage, seed=args.seed)
            task_actions = []
            for task in iter(Task):
                if task not in datasets_config.keys():
                    continue
                train_loader = tasks_config[task]['train_loader']
                task_actions.extend([task] * len(train_loader))
        with stream_redirect_tqdm() as orig_stdout:
            epoch_bar = tqdm(sample(task_actions, len(task_actions)), file=orig_stdout)
            model.train()
            global train_losses
            train_losses = defaultdict(list)
            for task_action in epoch_bar:
                task_weight = task2weight[task_action.name] if bool(task2weight) and len(task2weight) > 1 else None
                tasks_config_t = tasks_config[task_action]
                if args.fine_tune_task is not None:
                    print('epoch: {}, task_action: {}, task_weight: {}'.format(epoch, task_action, task_weight))
                train_loader = tasks_config_t['train_loader']
                epoch_bar.set_description(f'current task: {task_action.name} in epoch:{epoch}')
                data = next(iter(train_loader))
                optimizer.zero_grad(set_to_none=True)
                data_columns = [col for col in tasks_config_t['columns'] if col != 'label']
                position = None
                input_data = list(zip(*(data[col] for col in data_columns)))
                if len(data_columns) == 1:
                    input_data = list(map(operator.itemgetter(0), input_data))
                label = data['label']
                if tasks_config_t['task_type'] == 'res':
                    label = [e.to(torch.float32) if e.dtype == torch.float64 else e for e in label]
                    label = [e.to(device) for e in label]
                else:
                    if label.dtype == torch.float64:
                        label = label.to(torch.float32)
                    label = label.to(device)
                train_minibatch(input_data=input_data, task=task_action, task_weight=task_weight, label=label, model=model, optimizer=optimizer, adv_trainer=adv_trainer, at_rate=at_rate, at_method=at_method, pos=position, log_scale_flag=args.log_scale_flag, log_scale_flag2=args.log_scale_flag2)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)
                optimizer.step()
                if warmup_scheduler:
                    lr_scheduler.step()
                    warmup_scheduler.dampen()
            train_losses = dict(((k, sum(v) / len(v)) for k, v in train_losses.items()))
            print('train loss: ', sum(train_losses.values()) / len(train_losses), train_losses)
            del train_losses
            results_folder = Path(f"{args.output_dir.rstrip('/')}_{training_start}")
            models_path = results_folder / 'saved_models'
            models_path.mkdir(parents=True, exist_ok=True)
            eval_loss, _ = evaluate_task(model, epoch, tasks_config, datasets_config, results_folder, orig_stdout, eval_loader='dev_loader', val_by_ce_flag=args.val_by_ce_flag)
            _, test_result_df = evaluate_task(model, epoch, tasks_config, datasets_config, results_folder, orig_stdout, eval_loader='test_loader', val_by_ce_flag=args.val_by_ce_flag)
            if loss_pre is None or eval_loss < loss_pre:
                patience = 0
                loss_pre = eval_loss
                test_result_df.to_csv(str(results_folder / f'test_best_results.csv'), mode='w', index_label='Epoch')
                if args.save_model_flag:
                    torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'training_start': training_start}, str(models_path / f'epoch.pkl'))
                    # Save model configuration and tokenizer for inference
                    model.bert.config.save_pretrained(models_path)
                    model.tokenizer.save_pretrained(models_path)
            else:
                patience += 1
            if args.save_epoch_model_flag:
                torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'training_start': training_start}, str(models_path / f'epoch_{epoch}.pkl'))
            if patience >= args.patience:
                print('Early stoping. current patience: {}, current epoch: {} '.format(patience, epoch - patience))
                break
            else:
                print('Current patience: {}, current epoch: {} '.format(patience, epoch - patience))

def evaluate_task(model, epoch, tasks_config, datasets_config, results_folder, orig_stdout, eval_loader='dev_loader', val_by_ce_flag=False):
    model.eval()
    val_results = {}
    pred_results = {}
    task_columns = ['id', 'sentence2', 'sentence1', 'label', 'pred', 'label_id', 'pred_id']
    with torch.no_grad():
        task_bar = tqdm([task for task in Task], file=orig_stdout)
        loss_items = defaultdict(list)
        ce_loss_items = defaultdict(list)
        kl_loss_items = defaultdict(list)
        for task in task_bar:
            if task not in datasets_config.keys():
                continue
            print('epoch: {}, eval_loader: {}, task: {}'.format(epoch, eval_loader, task))
            task_bar.set_description(task.name)
            task_config_t = tasks_config[task]
            val_loader = task_config_t[eval_loader]
            id2label = dict(((k, v) for k, v in enumerate(task_config_t['class_names'])))
            if task_config_t['task_type'] == 'res':
                task_predicted_labels = [torch.empty(0, device=device)] * len(task_config_t['class_names'])
                task_labels = [torch.empty(0, device=device)] * len(task_config_t['class_names'])
            else:
                task_predicted_labels = torch.empty(0, device=device)
                task_labels = torch.empty(0, device=device)
            task_data = defaultdict(list)
            for val_data in val_loader:
                data_columns = [col for col in task_config_t['columns'] if col != 'label']
                position = None
                input_data = list(zip(*(val_data[col] for col in data_columns)))
                if task_config_t['task_type'] == 'res':
                    label = val_data['label']
                    label = [e.to(device=device, dtype=torch.float32) for e in label]
                    if len(data_columns) == 1:
                        input_data = list(map(operator.itemgetter(0), input_data))
                    model_output = model(input_data, label, task)
                    predicted_label = model_output[0]
                    for i in range(len(label)):
                        task_predicted_labels[i] = torch.hstack((task_predicted_labels[i], predicted_label[:, i].view(-1)))
                        task_labels[i] = torch.hstack((task_labels[i], label[i]))
                    for k in ['id', 'sentence1', 'sentence2']:
                        task_data[k].extend(val_data[k] if k in val_data else [''] * len(input_data))
                else:
                    label = val_data['label'].to(device)
                    if len(data_columns) == 1:
                        input_data = list(map(operator.itemgetter(0), input_data))
                    model_output = model(input_data, label, task)
                    if task_config_t['num_classes'] > 1:
                        predicted_label = torch.argmax(model_output[0], -1)
                    else:
                        predicted_label = model_output[0]
                    task_predicted_labels = torch.hstack((task_predicted_labels, predicted_label.view(-1)))
                    task_labels = torch.hstack((task_labels, label))
                    for k in ['id', 'sentence1', 'sentence2']:
                        task_data[k].extend(val_data[k] if k in val_data else [''] * len(input_data))
                loss_items[task.name].append(model_output[-1][0] if val_by_ce_flag else model_output[1].item())
                ce_loss_items[task.name].append(model_output[-1][0])
                kl_loss_items[task.name].append(model_output[-1][1])
            metrics = datasets_config[task].metrics
            w_f1_result = None
            for metric in metrics:
                if metric.__name__ in ['f1_score']:
                    metric_result = metric(task_labels.cpu(), task_predicted_labels.cpu(), average='macro')
                    w_f1_result = metric(task_labels.cpu(), task_predicted_labels.cpu(), average='weighted')
                elif metric.__name__ in ['accuracy_score']:
                    metric_result = metric(task_labels.cpu(), task_predicted_labels.cpu())
                elif metric.__name__ in ['pearsonr', 'spearmanr']:
                    metric_result = []
                    for i in range(len(task_predicted_labels)):
                        per_metric_result = metric(task_labels[i].cpu(), task_predicted_labels[i].cpu())
                        if hasattr(per_metric_result, "__getitem__"):
                            per_metric_result = per_metric_result[0]
                        metric_result.append(per_metric_result)
                if isinstance(metric_result, tuple):
                    metric_result = metric_result[0]
                if task in [Task.emobank]:
                    for i, item in enumerate(['V', 'A', 'D']):
                        key = (task.name, metric.__name__ + f'_{item}')
                        val_results[key] = metric_result[i]
                        print(f'eval_results[{eval_loader}, {task.name}, {metric.__name__}_{item}] = {val_results[key]}')
                else:
                    val_results[task.name, metric.__name__] = metric_result
                    print(f'eval_results[{eval_loader}, {task.name}, {metric.__name__}] = {val_results[task.name, metric.__name__]}')
                if metric.__name__ in ['f1_score']:
                    val_results[task.name, 'w_' + metric.__name__] = w_f1_result
                    print(f'eval_results[{eval_loader}, {task.name}, w_{metric.__name__}] = {w_f1_result}')
            val_results[task.name, 'loss'] = sum(loss_items[task.name]) / len(loss_items[task.name])
            print(f"eval_results[{eval_loader}, {task.name}, loss] = {val_results[task.name, 'loss']}")
            val_results[task.name, 'ce_loss'] = sum(ce_loss_items[task.name]) / len(loss_items[task.name])
            val_results[task.name, 'kl_loss'] = sum(kl_loss_items[task.name]) / len(loss_items[task.name])
            if eval_loader == 'test_loader':
                if task_config_t['task_type'] == 'res':
                    print('Res matrix: ')
                    print(val_results)
                else:
                    target_names = task_config_t['class_names']
                    print('Fine-grained matrix: ')
                    print(classification_report(task_labels.cpu(), task_predicted_labels.cpu(), labels=list(range(len(target_names))), target_names=target_names, digits=4, zero_division=0))
                    cls_report = classification_report(task_labels.cpu(), task_predicted_labels.cpu(), labels=list(range(len(target_names))), target_names=target_names, output_dict=True, zero_division=0)
                    if task.name == 'tweeteval_sentiment':
                        val_results[task.name, 'macro_recall'] = cls_report['macro avg']['recall']
                    elif task.name in ['tweeteval_stance']:
                        f1_against = cls_report['against']['f1-score']
                        f1_favor = cls_report['favor']['f1-score']
                        val_results[task.name, 'af_f1'] = (f1_against + f1_favor) / 2
                    elif task.name in ['tweeteval_irony']:
                        val_results[task.name, 'irony_f1'] = cls_report['irony']['f1-score']
                    print('Confusion_matrix: ')
                    print(confusion_matrix(y_true=task_labels.cpu(), y_pred=task_predicted_labels.cpu(), normalize='true'))
            task_data['sentence2'] = task_data.pop('sentence2')
            task_data['sentence1'] = task_data.pop('sentence1')
            if task_config_t['task_type'] == 'res':
                task_data['label_id'] = torch.stack(task_labels).permute(1, 0).cpu().detach().numpy().tolist()
                task_data['pred_id'] = torch.stack(task_predicted_labels).permute(1, 0).cpu().detach().numpy().tolist()
                task_data['label'] = list(task_data['label_id'])
                task_data['pred'] = list(task_data['pred_id'])
            else:
                task_data['label_id'] = task_labels.cpu().detach().numpy().astype(np.int16)
                task_data['pred_id'] = task_predicted_labels.cpu().detach().numpy().astype(np.int16)
                task_data['label'] = list(map(lambda e: id2label[e], task_data['label_id']))
                task_data['pred'] = list(map(lambda e: id2label[e], task_data['pred_id']))
            pred_results[task.name] = pd.DataFrame(data=task_data, columns=task_columns)
    result_df = pd.DataFrame(data=val_results, index=[epoch])
    result_df.to_csv(str(results_folder / f"{eval_loader.split('_')[0]}_results.csv"), mode='a', index_label='Epoch')
    pred_writer = pd.ExcelWriter(str(results_folder / f"{eval_loader.split('_')[0]}_predictions.xlsx"), engine='openpyxl')
    for e in pred_results.keys():
        pred_results[e].to_excel(pred_writer, sheet_name=e, index=None)
    pred_writer.close()
    return (sum([sum(ll) / len(ll) for ll in loss_items.values()]) / len(loss_items), result_df)
if __name__ == '__main__':
    main()
