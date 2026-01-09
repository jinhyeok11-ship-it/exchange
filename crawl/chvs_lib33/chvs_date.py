import pandas as pd
import re

from datetime import datetime, timedelta


def date_maker(date_format, time_delta = 0, base_yyyymmdd = ''):
    if base_yyyymmdd == '':
        base_yyyymmdd = datetime.today()
    else:
        base_yyyymmdd = datetime.strptime(base_yyyymmdd, '%Y%m%d')

    return (base_yyyymmdd + timedelta(time_delta)).strftime(date_format)


def millis():
    return int((datetime.utcnow() - datetime(1970, 1, 1)).total_seconds() * 1000)


def print_quarter(yyyymmdd):
    return (int(yyyymmdd[4:6])-1)//3 + 1


def year_list(from_yyyymmdd, to_yyyymmdd):
    return list(str(year) for year in range(int(from_yyyymmdd[:4]), int(to_yyyymmdd[:4])+1))


def month_list(from_yyyymmdd, to_yyyymmdd):
    return pd.date_range(from_yyyymmdd, to_yyyymmdd, freq='MS').strftime("%Y%m").tolist()


def date_change_to_yyyymmdd(date_series):
    new_date_list = []
    
    for dt in date_series:
        
        dt = str(dt).strip()
        # dt = re.sub(r'[^0-9]', '', dt)
        dt = re.sub(r'[^0-9W]', '', dt)
        
        if len(dt) == 4:
            new_date_list.append(
                (pd.to_datetime(dt, format='%Y') + pd.tseries.offsets.BYearEnd(1)).strftime("%Y%m%d")
            )
        elif len(dt) == 6:
            new_date_list.append(
                (pd.to_datetime(dt, format='%Y%m') + pd.tseries.offsets.BusinessMonthEnd(1)).strftime("%Y%m%d")
            )
        elif len(dt) == 9:
            freq_mode = f'WOM-{dt[8:9]}FRI'
            new_date_list.append(
                pd.date_range(
                    f'{dt[0:4]}-{dt[4:6]}', datetime.today(), freq = freq_mode
                ).strftime("%Y%m%d").to_list()[0]
            )
        # elif len(date_series[0]) == 8:
        else:
            new_date_list.append(dt)
            
    return new_date_list


### 07-08 kepco 
def date_validate_yyyy_dot_mm(yyyy_dot_mm):
    yyyy_dot_mm = str(yyyy_dot_mm).strip()
    
#     if type(yyyy_dot_mm) != str:
#         yyyy_dot_mm = str(yyyy_dot_mm)
    
    yyyy_dot_mm = "".join(yyyy_dot_mm.split())
    
    try:
        datetime.strptime(yyyy_dot_mm, '%Y.%m')
        return True
    except ValueError:
        return False

    
def date_format_change(str_datetime, old_date_format, new_date_format):
    return datetime.strptime(str_datetime, old_date_format).strftime(new_date_format)


if __name__ == '__main__':
    from_yyyymmdd = date_maker('%Y%m%d', -90)
    to_yyyymmdd = date_maker('%Y%m%d', 0)

    print(from_yyyymmdd)
    print(to_yyyymmdd)

    print('-----------------------')

    print(millis())