#!/bin/bash
# Ascend 环境变量统一入口，在启动服务前 source 一次

export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
export PATH=$ASCEND_TOOLKIT_HOME/bin:$PATH
export LD_LIBRARY_PATH=$ASCEND_TOOLKIT_HOME/lib64:$LD_LIBRARY_PATH
export PYTHONPATH=$ASCEND_TOOLKIT_HOME/python/site-packages:$PYTHONPATH

# 你之前已经在 ~/.bashrc 里 export 过，可以保留，
# 这里只是保证服务启动时环境绝对正确。
