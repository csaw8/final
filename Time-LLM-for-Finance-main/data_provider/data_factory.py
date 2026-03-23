from data_provider.data_loader import Dataset_AStock
from torch.utils.data import DataLoader

# 仅保留AStock映射，彻底解决ImportError
data_dict = {
    'AStock': Dataset_AStock,
}

def data_provider(args, flag):
    # 如果输入的args.data不在字典里，默认强制使用AStock
    if args.data in data_dict:
        Data = data_dict[args.data]
    else:
        Data = Dataset_AStock
        
    timeenc = 0 if args.embed != 'timeF' else 1
    
    # 统一参数逻辑
    shuffle_flag = False if flag == 'test' else True
    drop_last = True
    batch_size = args.batch_size
    freq = args.freq

    # 实例化数据集
    data_set = Data(
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=timeenc,
        freq=freq
    )
    
    print(f"数据加载成功 | 状态: {flag} | 样本量: {len(data_set)}")
    
    # 封装DataLoader
    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=args.num_workers,
        drop_last=drop_last
    )
    return data_set, data_loader