"""
main.py

注意：
  - 训练 (a_train) 需要用 torchrun 启动以支持多卡：
      torchrun --nproc_per_node=2 a_train.py   # 2卡
      torchrun --nproc_per_node=4 a_train.py   # 4卡
      python a_train.py                         # 单卡

  - 测试 (b_test) 直接用 python 运行即可（单卡）：
      python b_test.py

  - 直接运行 main.py 会串行执行训练+测试，适合单卡调试：
      python main.py
"""
import a_train as train_module
import b_test as test_module

if __name__ == '__main__':
    train_module.main()
    test_module.main()