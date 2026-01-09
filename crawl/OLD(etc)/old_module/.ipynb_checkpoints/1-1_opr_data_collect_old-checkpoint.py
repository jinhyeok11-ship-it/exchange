#!/usr/bin/env python
# coding: utf-8

'''
해당 파일은 Crack 가격 예측을 목적으로 활용되는 데이터들을 수집하기 위한 코드다.
이번 과제에서 새로 생성한 CrackFunction.py 파일을 사용한다.
'''

##### 01. package 불러오기
import sys

from datetime import datetime as dt
from datetime import timedelta
from dateutil.relativedelta import relativedelta

from glob import glob
import pandas as pd
import dlp
import os
import shutil
from pathlib import Path
import time

from crack_packages import DBOpenCrack
from crack_packages import crawling_function_gdelt

from crack_packages.CrackFunction import *
from eyai import util as ut

import multiprocessing
import time

##### 01. 폴더 생성
today = dt.today().strftime("%Y-%m-%d") ## 필요시 지정
create_daily_dir(TODAY = today)

start = dt.today()
pool = multiprocessing.Pool()

args_input_FRED = {'src1' : 'FRED', 'TODAY' : today}
args_input_EIA = {'src1' : 'EIA', 'TODAY' : today}
args_input_GDELT = {'src1' : 'GDELT', 'TODAY' : today}

ret1 = pool.map(multiprocessing_crawler, [args_input_FRED, args_input_EIA])
pool.close()
pool.join()

end = dt.today()

multiprocessing_crawler(args_input_GDELT)

end = dt.today()

print(">>>>>>>>>>> 1-1. 데이터 수집 완료")
print(end - start)