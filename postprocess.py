import json
import time
import os
import numpy as np
import utils
import argparse

bers2remove = ['ldpc_iters']
names2switch = {'baseline': 'Bits baseline', 'ldpc': 'LDPC', 'ldpc_bursty': 'LDPC-bursty', 'gnn': 'FG-GNN', 'gnn_1': 'FG-GNN', 'nemp':'NEMP'}
properties = {'Bits baseline': ['--', 'black', 0.5], 'LDPC': ['x-', 'C2', 1], 'LDPC-bursty': ['+-', 'C1', 1], 'FG-GNN': ['.-', 'C0', 1], 'NEMP': ['.-', 'black', 1]}

def save_ber(args, bers, flip_probs):
    for i, flip_prob in enumerate(flip_probs):
        path = 'outputs/%s/%.3f' % (args.exp_name, flip_prob)
        if not os.path.exists(path):
            os.makedirs(path)
        bers_dict = {}
        for key in bers:
            # bers[key] 现在是一个字典，键是flip_prob，值是对应的BER
            if isinstance(bers[key], dict):
                # 如果bers[key]是字典（flip_prob -> BER），获取当前flip_prob对应的值
                flip_prob_rounded = round(float(flip_prob), 5)
                if flip_prob_rounded in bers[key]:
                    bers_dict[key] = bers[key][flip_prob_rounded]
                else:
                    # 如果找不到精确匹配，尝试最近的匹配
                    bers_dict[key] = bers[key][min(bers[key].keys(), key=lambda x: abs(x - flip_prob_rounded))]
            else:
                # 兼容旧格式（如果bers[key]是列表）
                if isinstance(key, str):
                    bers_dict[key] = bers[key][i] if isinstance(bers[key], (list, tuple)) else bers[key]
                else:
                    key_str = "%.3f" % key
                    bers_dict[key_str] = bers[key][i] if isinstance(bers[key], (list, tuple)) else bers[key]
        f_content = json.dumps(bers_dict)
        file_name = str(time.time()) + '.txt'
        with open(path + "/" + str(file_name), "w") as text_file:
            text_file.write(f_content)


def list_folders(path):
    folders = next(os.walk(path))[1]
    # 只处理能转换为float的目录名（flip_prob目录），忽略其他目录如'decoded_images'
    # 并且只返回包含文件的目录
    valid_folders = []
    for folder in folders:
        try:
            flip_prob = float(folder)
            folder_path = os.path.join(path, folder)
            # 检查目录是否包含.txt文件
            if any(f.endswith('.txt') for f in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, f))):
                valid_folders.append(flip_prob)
        except (ValueError, OSError):
            # 忽略不能转换为float的目录或无法访问的目录
            pass
    valid_folders.sort()
    folders = ['%.3f' % x for x in valid_folders]
    return folders


def remove_key(dict, keys):
    for key in keys:
        del dict[key]
    return dict

def switch_keys(dict, new_keys):
    # 先收集需要修改的键，避免在迭代时修改字典
    keys_to_switch = []
    for old_key in dict:
        if old_key in names2switch:
            keys_to_switch.append(old_key)

    # 然后进行键的替换
    for old_key in keys_to_switch:
        dict[new_keys[old_key]] = dict[old_key]
        del dict[old_key]
    return dict


class Postprocessor:
    def __init__(self, exp_name):
        self.exp_name = exp_name
        self.path = 'outputs/%s' % exp_name
        self.path_flip_prob = self.path + '/%s'
        self.num_processed_files = 0
        self.bers = self.load_bers_all()

    def load_bers_all(self):
        """
        bers
            - flip_prob a
                - baseline
                    [total, num]
                - ldpc
                    [total, num]
                grin
                    [total, num]
            - flip_prob b
            - flip_prob c
        """
        bers = {}
        for flip_prob in list_folders(self.path):
            bers[flip_prob] = {}
            path_flip_prob = self.path_flip_prob % flip_prob
            self.load_bers_flip_prob(path_flip_prob, bers[flip_prob])
        return bers

    def load_bers_flip_prob(self, path_flip_prob, bers):
        for file in os.listdir(path_flip_prob):
            if file[-3:] == 'txt':
                f = open(path_flip_prob + "/" + file, "r")
                content = json.loads(f.read())
                for key in content:
                    if key not in bers:
                        bers[key] = [content[key], 1., content[key]]
                    else:
                        bers[key][0] += content[key]
                        bers[key][1] += 1.
                        bers[key][2] = bers[key][0]/bers[key][1]
                self.num_processed_files += 1

    def __dict2np(self):
        flip_probs = []
        bers = {}
        for flip_prob in self.bers:
            flip_probs.append(float(flip_prob))
            for key in self.bers[flip_prob]:
                if key not in bers:
                    bers[key] = []
                bers[key].append(self.bers[flip_prob][key][2])

        for key in bers:
            bers[key] = np.array(bers[key], dtype=np.float32)

        return np.array(flip_probs, dtype=np.float32), bers

    def get_flip_prob_bers(self):
        return self.__dict2np()

    def generate_plot(self, log_scale=True):
        flip_prob, bers = self.__dict2np()
        bers = remove_key(bers, bers2remove)
        bers = switch_keys(bers, names2switch)
        utils.plot_bers(flip_prob, bers, save_path=self.path + "/figure.png", y_log_scale=log_scale, properties=properties, x_label='Flip Probability')


def main(args):
    exp_name_model = args.exp_name
    for bursty_s in args.bursty_s_arr_test:
        print("Testing for bursty sigma %.1f" % bursty_s)
        args.exp_name = exp_name_model + "_%s_%.1f" % ("test_sigma", bursty_s)
        post = Postprocessor(args.exp_name)
        post.generate_plot(args.log_scale)
    args.exp_name = exp_name_model


def main_second_plot(args, flip_prob=0.05):
    exp_name_model = args.exp_name
    burst_arr = args.bursty_s_arr_test
    bers_dict = {}
    """
    burst_arr: [0, 1, 2, 3, 4, 5]
    bers_dict: {'baseline': [0.2, 0.1, 0.05, 0.01, 0.002, 0.0005], 'ldpc': ...}
    """
    for bursty_s in args.bursty_s_arr_test:
        print("Testing for bursty sigma %.1f" % bursty_s)
        exp_name_burst = exp_name_model + "_%s_%.1f" % ("test_sigma", bursty_s)
        post = Postprocessor(exp_name_burst)
        bers = post.bers
        bers = bers["%.3f" % flip_prob]
        for key in bers:
            if key not in bers_dict:
                bers_dict[key] = []
            bers_dict[key].append(bers[key][2])

    bers_dict = remove_key(bers_dict, bers2remove)
    bers_dict = switch_keys(bers_dict, names2switch)
    utils.plot_bers(burst_arr, bers_dict, save_path="outputs/" + args.exp_name + "/bursty_plot_%.3f.png" % flip_prob, y_log_scale=True, properties=properties, x_label='Flip Probability')



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Postprocessor')
    parser.add_argument('--exp_name', type=str, default='exp_325')
    parser.add_argument('--bursty_s_arr_test', default=[0, 1, 2, 3, 4, 5])
    parser.add_argument('--log_scale', type=int, default=1)
    args = parser.parse_args()

    main_second_plot(args, flip_prob=0.05)
    main(args)