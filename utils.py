import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import os
import numpy as np
import json
import time



def plot_bers(flip_probs, bers, title='', y_log_scale=True, save_path=None, properties=None, x_label='Flip Probability'):
    '''
    Plot BER vs Flip Probability for BSC channel
    :param flip_probs: array of flip probabilities
    :param bers: dictionary of BER values for different methods
    :param title: plot title
    :param y_log_scale: whether to use log scale for y-axis
    :param save_path: path to save the plot
    :param properties: properties for different lines
    :return:
    '''
    plt.figure()
    if y_log_scale:
        plt.yscale("log")
    for key in bers:
        if properties is not None and key in properties:
            plt.plot(flip_probs, bers[key], properties[key][0], color=properties[key][1], alpha=properties[key][2])
        else:
            plt.plot(flip_probs, bers[key])
    plt.ylabel("Bit Error Rate")
    plt.xlabel(x_label)
    plt.legend(list(bers.keys()))
    plt.title(title)
    #plt.show()
    if save_path is not None:
        plt.savefig(save_path, dpi=250)

def plot_bers_old(bers, flip_probs, title='Plot', y_log_scale=True):
    plt.figure()
    if y_log_scale:
        plt.yscale("log")
    plt.plot(flip_probs, bers[0])
    plt.plot(flip_probs, bers[1])
    plt.plot(flip_probs, bers[2])
    plt.ylabel("Bit Error Rate")
    plt.xlabel("Flip Probability")
    plt.legend(['baseline', 'ldpc', 'grin'])
    plt.title(title)
    plt.show()

def create_folders(args):
    if not os.path.exists('outputs'):
        os.makedirs('outputs')
    if not os.path.exists('outputs/%s' % args.exp_name):
        os.makedirs('outputs/%s' % args.exp_name)

def adjust_learning_rate(args, optimizer, epoch):
    """Sets the learning rate to the initial LR decayed by 10 every 30 epochs"""
    lr = args.lr * (0.5 ** (epoch // args.epochs_decay))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

def printProgressBar (iteration, total, prefix = '', suffix = '', decimals = 1, length = 100, fill = '█', printEnd = "\r"):
    """
    Call in a loop to create terminal progress bar
    @params:
        iteration   - Required  : current iteration (Int)
        total       - Required  : total iterations (Int)
        prefix      - Optional  : prefix string (Str)
        suffix      - Optional  : suffix string (Str)
        decimals    - Optional  : positive number of decimals in percent complete (Int)
        length      - Optional  : character length of bar (Int)
        fill        - Optional  : bar fill character (Str)
        printEnd    - Optional  : end character (e.g. "\r", "\r\n") (Str)
    """
    percent = ("{0:." + str(decimals) + "f}").format(100 * (iteration / float(total)))
    fraction = "(%d/%d)" % (iteration, total)
    filledLength = int(length * iteration // total)
    bar = fill * filledLength + '-' * (length - filledLength)
    print('\r%s |%s| %s%% %s %s' % (prefix, bar, percent, fraction, suffix), end = printEnd)
    # Print New Line on Complete
    if iteration == total:
        print()


def print_flip_prob_bers(flip_prob_arr, bers):
    if type(bers) == type({}):
        bers = [bers[key] for key in flip_prob_arr]

    flip_prob_string = "Flip Probs"
    ber_string = "BERs"
    for i in range(len(flip_prob_arr)):
        flip_prob_string += " \t %.3f   "
        ber_string += " \t %.4f"

    print(flip_prob_string % tuple(flip_prob_arr))
    print(ber_string % tuple(bers))

if __name__ == '__main__':
    flip_probs = np.arange(0.01, 0.1, 0.01)
    bers = [np.array(range(len(flip_probs))) + i for i in range(3)]
    plot_bers(flip_probs, bers, title='BSC Channel BER Plot')