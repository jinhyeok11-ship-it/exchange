# -*- coding: utf-8 -*-
#pip install pymssql # MSSQL 관련 Package, 최초 한번만 설치
import pymssql as ps
import time
import pandas as pd
# DataBase 연결 함수
# Table 정보를 이용하여 해당되는 환경으로 접속한다.
# 첫번째 인자 : 개발계 0, 운영계 1
# 두번째 인자 : Table 명 (스키마 "data." 까지 입력한다.) 예:data.tb_chvs_l1_pu_pc_base_fcst_20_top30_scld_h
def conn(dest, table_name_list):
    try :    
        # RDS 접속 정보 초기화
        dbsvr_url = ''
        dbsvr_user = ''
        dbsvr_pswd = ''
        dbsvr_name = ''

        # 개발계 또는 운영계 정보 확인
        # 개발계 인경우
        # RDBMS 개발환경 정보
        if dest == 0 :
            dbsvr_url = 'rds-an2-rnd-sdx-price-pred.cbscuvjlana5.ap-northeast-2.rds.amazonaws.com'
            dbsvr_user = 'admin'
            dbsvr_pswd = 'pricepred2022!'
            print("개발계 환경접속")

        # 운영계 인경우
        # RDBMS 운영환경 정보 
        else :
            dbsvr_url = 'rds-an2-cxo-prd-aios-price-pred-db-1.ccgxhghnjhot.ap-northeast-2.rds.amazonaws.com'
            dbsvr_user = 'lgcadmin'
            dbsvr_pswd = '#K+Kpc(uzeK8JI_n'
            print("운영계 환경접속")

        # TableSpace 명칭은 Table 이름으로 검색하여 처리
         # Level0 Table 인 경우
        if table_name_list[0] == 'tb_chvs_l0_pu_pc_var_meta_m' or \
        table_name_list[0] == 'tb_chvs_l0_pu_pc_postfix_meta_m' or \
        table_name_list[0] == 'tb_chvs_l0_pu_pc_ti_meta_m' :
            if dest == 0 :
                dbsvr_name = 'chvs_sdx_lchacollrp01_hq_pu_price_pred_l0'
            else :
                dbsvr_name = 'chvs_prd_lchacollrp01_hq_pu_price_pred_l0'
            table_name_list[0] = 'meta.'+table_name_list[0]
            print("L1 Tablespace 선택 및 Table 명: ", table_name_list)
        # Level1 Table 인 경우
        elif table_name_list[0] == 'tb_chvs_l1_pu_pc_naph_ranksum_with_rank_s' or \
        table_name_list[0] == 'tb_chvs_l1_pu_pc_naph_model_feat_list_f' or \
        table_name_list[0] == 'tb_chvs_l1_pu_pc_base_fcst_20_top30_scld_h' or \
        table_name_list[0] == 'tb_chvs_l1_pu_pc_base_fcst_40_top30_scld_h' or \
        table_name_list[0] == 'tb_chvs_l1_pu_pc_base_fcst_60_top30_scld_h' :
            if dest == 0 :
                dbsvr_name = 'chvs_sdx_hq_pu_aios_price_pred_mod_l1'
            else :
                dbsvr_name = 'chvs_prd_hq_pu_aios_price_pred_mod_l1'
            table_name_list[0] = 'MOD.'+table_name_list[0]
            print("L1 Tablespace 선택 및 Table 명: ", table_name_list)
        # Level2 Table 인 경우
        elif table_name_list[0] == 'tb_chvs_l2_pu_pc_sig_pred_rslt_h' or \
        table_name_list[0] == 'tb_chvs_l2_pu_pc_type_pred_new_rslt_h' or \
        table_name_list[0] == 'tb_chvs_l2_pu_pc_type_pred_rslt_h' or \
        table_name_list[0] == 'tb_chvs_l2_pu_pc_base_pred_rslt_h' or \
        table_name_list[0] == 'tb_chvs_l2_pu_pc_base_feat_list_h' or \
        table_name_list[0] == 'tb_chvs_l2_pu_pc_news_pred_rslt_h' or \
        table_name_list[0] == 'tb_chvs_l2_pu_pc_type_pred_rank_h' or \
        table_name_list[0] == 'tb_chvs_l2_pu_pc_avg_pred_rslt_h' or \
        table_name_list[0] == 'tb_chvs_l2_pu_pc_pred_accr_h' or \
        table_name_list[0] == 'tb_crack_real_val' or \
        table_name_list[0] == 'tb_crack_pred_val' or \
        table_name_list[0] == 'tb_crack_pred_ens_half_m' or \
        table_name_list[0] == 'tb_crack_trend_ens_detail' or \
        table_name_list[0] == 'tb_real_crack_signal' or \
        table_name_list[0] == 'tb_crack_pred_accr' or \
        table_name_list[0] == 'tb_past_trend' or \
        table_name_list[0] == 'tb_brent_pred_half_m' or \
        table_name_list[0] == 'tb_mopj_pred_half_m' or \
        table_name_list[0] == 'tb_crack_index_influence_rank' or \
        table_name_list[0] == 'tb_crack_index_influence_pie' or \
        table_name_list[0] == 'tb_real_crack_europe' or \
        table_name_list[0] == 'tb_real_crack_asia' :
            if dest == 0 :
                dbsvr_name = 'chvs_sdx_hq_pu_aios_price_pred_vs_l2'
            else :
                dbsvr_name = 'chvs_prd_hq_pu_aios_price_pred_vs_l2'
            table_name_list[0] = 'VS.'+table_name_list[0]
            print("L2 Tablespace 선택 및 Table 명: ", table_name_list)
            
            # 정의되지 않은 Table인 경우 오류 처리
        else :
            print("Do Not define Table Name : ", table_name_list[0])
            return -1 

        db = ps.connect(dbsvr_url, dbsvr_user, dbsvr_pswd, dbsvr_name)  
        print(f"DB접속성공 : {db}")

        return db
    except Exception as e:
        print(f"conn() 예상치 못한 에러가 발생하였습니다. : {e}")
        return -1

# 데이터 삽입 함수
# 첫째인자 : 데이터 프레임 데이터프레임은 저장될 TABLE 구조와 100%동일할것 - 다른 경우 저장이 안됨
# 두번째 인자 : 저장할 테이블 명
# 세번째 인자 : 개발계 0, 운영계 1 - 0으로 셋팅한경우 개발계환경으로 저장, 1로 셋팅한 경우 실 운영계 저장
# 네번째 인자 : 한번에 인서트할 갯수 (기본 20개이며, 한개씩하고 싶으면 1로 셋팅) 1~100개 사이 값
def save_data(df, table_name, dest, cnt=20) :
    try :
        #데이터 체크
        if df.shape[0] <= 0 :
            print("데이터를 확인하세요. 처리불가")
            return False;

        # 환경정보 체크
        if dest !=0 and dest != 1 :
            print("DB타켓을 확인하세요. 처리불가")
            return False;

        # 한번에 인서트할 수 체크
        if cnt <=0 or cnt > 100:
            print("한번에 삽입가능한 갯수는 1~100개 사이입니다.")
            return False;

        # DB 커넥션 처리
        table_name_ori = table_name
        table_name_list = [table_name]
        con = conn(dest, table_name_list)
        table_name = table_name_list[0]

        if con == -1 :
            print("DB접속 실패. 확인 바랍니다.")
            return False;

        cur = con.cursor()

        sql = f"""SELECT
                B.name AS [Table]
                ,A.name AS [Colum]
                FROM syscolumns A
                JOIN sysobjects B ON B.id = A.id
                WHERE A.status = 128
                AND B.name = '{table_name_ori}'"""

        cur.execute(sql)
        row = cur.fetchone()
        identity_col = ""
        while row:
            identity_col = row[1]
            row = cur.fetchone()

        #identity_col = row[1]
        #print(identity_col)
        #while row:
        #    identity_col = row[1]

        # table 의 컬럼 갯수를 추출한다.
        #cur.execute(f"select count(*) as ColCnt from dbo.syscolumns where id=object_id('{table_name}')") 
        cur.execute(f"SELECT DATA_TYPE, COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME = '{table_name_ori}'")
        row = cur.fetchone()

        # 컬럼수에 따라 자동처리되게 구현
        temp_col = '('
        rowcnt = 0
        while row:
#             print("컬럼타입 : ", row[0])
            # 처리하지 않는다.
            if row[1] == identity_col :
                print("Identity 타입임 처리안함")
                pass
            elif row[0] == 'varchar' or row[0] == 'char' or row[0] == 'ntext' or row[0] == 'nvarchar' :
                temp_col += '\'%s\','
            else :
                temp_col += '%s,'
            row = cur.fetchone()
            rowcnt+=1

        temp_col = temp_col.rstrip(',')
        temp_col += '),'

        # 인자
#         print(f"[한번에 삽입할 수 : {cnt}]\n[Insert 할 전체 데이터 row 수 : {df.shape[0]}]\n[Table Column 수 : {rowcnt}]")

        # 처리시간을 구하기 위하여 시간 저장
        s = time.time()
        sql = f"insert into {table_name} values "
        data = []
        err_idx_stt = -1 # 에러 시작 인덱스
        err_idx_end = -1 # 에러 종료 인덱스
        result = False;
        
        # NaN 값 제거, RDBMS에서는 NaN 값 처리 안됨
        df = df.fillna('')
        
        for idx, i in enumerate(df.values):
            if err_idx_stt == -1 :
                err_idx_stt = idx
            err_idx_end = idx
            
            sql += temp_col
            for j in i:
                #data.append(str(j))
                
                if type(j)==str: 
                    if j.find("'") > -1:
                        j=j.replace("'","")
                
                # 정보 초기화
                if j == '' :
                    j = 0
                
                data.append(j)
             
            # 20번씩 한번에 저장처리
            if (idx+1) % cnt == 0:
                try :
                    sql = sql.rstrip(',')
                    sql = sql % tuple(data)
                    
                    cur.execute(sql)
                    
                    #cur.execute(sql, tuple(data))
                    con.commit()
                    result = True
#                     target_cols = str(df.columns.to_list()).replace("[",'(').replace("]",')')
                    sql = f"insert into {table_name} values "
                    data = []
                    err_idx_stt = -1 # 시작포인트 초기화
                except Exception as e:
                    con.rollback()
#                     print(f"save_data 내 execute() 오류발생함 Skip 처리 : {e} - 쿼리[{sql}]")
#                     print(f"save_data Errindex (DF기준) : {err_idx_stt} ~ {err_idx_end}")
                    sql = f"insert into {table_name} values "
                    data = []
                    continue
        
        # 리스트 내용이 있는 경우에만 마지막으로 실행
        if err_idx_stt == -1 :
            err_idx_stt = err_idx_end
                
        sql = sql.rstrip(',') 
        if len(data) != 0 :
            sql = sql % tuple(data)
            cur.execute(sql)
            #cur.execute(sql,tuple(data))
            con.commit()
            result = True

        #con.commit()
        cur.close()
        
        # 결과 체크
        if (result) :
            print(f"DB Insert Row 수 및 소요시간 : [{df.shape[0]} row] [{round(time.time()-s,3)} 초]")
        else :
            print(f"DB Insert 실패. Data를 확인하십시요.")
            return False
            
        return True
    except Exception as e:
        #con.commit()
        con.rollback()
        cur.close()
#         print(f"save_data() 오류발생함 Skip 처리 : {e} - 쿼리[{sql}]")
        print(f"save_data Errindex (DF기준) : {err_idx_stt} ~ {err_idx_end}")
        return -1

# def save_data(df, table_name, dest, cnt=20) :
#     try :
#         #데이터 체크
#         if df.shape[0] <= 0 :
#             print("데이터를 확인하세요. 처리불가")
#             return False;

#         # 환경정보 체크
#         if dest !=0 and dest != 1 :
#             print("DB타켓을 확인하세요. 처리불가")
#             return False;

#         # 한번에 인서트할 수 체크
#         if cnt <=0 or cnt > 100:
#             print("한번에 삽입가능한 갯수는 1~100개 사이입니다.")
#             return False;

#         # DB 커넥션 처리
#         table_name_ori = table_name
#         table_name_list = [table_name]
#         con = conn(dest, table_name_list)
#         table_name = table_name_list[0]

#         if con == -1 :
#             print("DB접속 실패. 확인 바랍니다.")
#             return False;

#         cur = con.cursor()

#         sql = f"""SELECT
#                 B.name AS [Table]
#                 ,A.name AS [Colum]
#                 FROM syscolumns A
#                 JOIN sysobjects B ON B.id = A.id
#                 WHERE A.status = 128
#                 AND B.name = '{table_name_ori}'"""

#         cur.execute(sql)
#         row = cur.fetchone()
#         identity_col = ""
#         while row:
#             identity_col = row[1]
#             row = cur.fetchone()

#         #identity_col = row[1]
#         #print(identity_col)
#         #while row:
#         #    identity_col = row[1]

#         # table 의 컬럼 갯수를 추출한다.
#         #cur.execute(f"select count(*) as ColCnt from dbo.syscolumns where id=object_id('{table_name}')") 
#         cur.execute(f"SELECT DATA_TYPE, COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME = '{table_name_ori}'")
#         row = cur.fetchone()

#         # 컬럼수에 따라 자동처리되게 구현
#         temp_col = '('
#         rowcnt = 0
#         while row:
#             print("컬럼타입 : ", row[0])
#             # 처리하지 않는다.
#             if row[1] == identity_col :
#                 print("Identity 타입임 처리안함")
#                 pass
#             elif row[0] == 'varchar' or row[0] == 'char' or row[0] == 'ntext' or row[0] == 'nvarchar' :
#                 temp_col += '\'%s\','
#             else :
#                 temp_col += '%s,'
#             row = cur.fetchone()
#             rowcnt+=1

#         temp_col = temp_col.rstrip(',')
#         temp_col += '),'

#         # 인자
#         print(f"[한번에 삽입할 수 : {cnt}]\n[Insert 할 전체 데이터 row 수 : {df.shape[0]}]\n[Table Column 수 : {rowcnt}]")
#     except Exception as e:
#         con.commit()
#         con.rollback()
#         cur.close()
#         print(f"save_data() 오류발생함 Skip 처리 : {e} - 쿼리[{sql}]")
#         # print(f"save_data Errindex (DF기준) : {err_idx_stt} ~ {err_idx_end}")
#         return -1
# 데이터 삭제 함수    
# 첫번째 인자 : 저장할 테이블 명
# 두번째 인자 : 조건절을 입력 예:cond = "where pred_date between '2018-05-01' and '2018-05-01'"
# 세번째 인자 : 개발계 0, 운영계 1 - 0으로 셋팅한경우 개발계환경으로 처리, 1로 셋팅한 경우 실 운영계 처리
def delete_data(table_name, cond, dest) :
    try :
        # 환경정보 체크
        if dest !=0 and dest != 1 :
            print("DB타켓을 확인하세요. 처리불가")
            return False;       
        
        # dictionary 키 수량 체크
        cnt = len(cond)
        if cnt <=0 :
            print("조건절을 확인하세요. 처리불가")
            return False;   
        
        # DB 커넥션 처리
        table_name_list = [table_name]
        con = conn(dest, table_name_list)
        table_name = table_name_list[0]
        
        if con == -1 :
            print("DB접속 실패. 확인 바랍니다.")
            return False;
     
        cur = con.cursor() 

        # 처리시간을 구하기 위하여 시간 저장
        s = time.time()
        sql = f"delete from {table_name} {cond}"
        # 쿼리문 출력
        print(sql)
        cur.execute(sql)
        delcnt = cur.rowcount
        con.commit()
        cur.close()
        
        print(f"DB delete Row 수 및 소요시간 : [{delcnt} row] [{round(time.time()-s,3)} 초]")
       
        return True
    except Exception as e:
        con.rollback()
        cur.close()
        print(f"delete_data() 예상치 못한 에러가 발생하였습니다. : {e}")
        return -1

# 테이블 초기화 Truncate 함수 (데이터 전부 한번에 삭제처리)
# 첫번째 인자 : Truncate 테이블 명
# 세번째 인자 : 개발계 0, 운영계 1 - 0으로 셋팅한경우 개발계환경으로 처리, 1로 셋팅한 경우 실 운영계 처리
def truncate_data(table_name, dest) :
    try :
        # 환경정보 체크
        if dest !=0 and dest != 1 :
            print("DB타켓을 확인하세요. 처리불가")
            return False;       
        
        # DB 커넥션 처리
        table_name_list = [table_name]
        con = conn(dest, table_name_list)
        table_name = table_name_list[0]
        if con == -1 :
            print("DB접속 실패. 확인 바랍니다.")
            return False;
     
        cur = con.cursor() 

        # 처리시간을 구하기 위하여 시간 저장
        s = time.time()
        sql = f"truncate table {table_name}"
        # 쿼리문 출력
        print(sql)
        cur.execute(sql)
        con.commit()
        cur.close()
        
        print(f"DB truncate 소요시간 : [{round(time.time()-s,3)} 초]")
       
        return True
    except Exception as e:
        con.rollback()
        cur.close()
        print(f"truncate() 예상치 못한 에러가 발생하였습니다. : {e}")
        return -1

# 데이터 수정 함수
# 첫번째 인자 : 수정할 테이블 명
# 두번째 인자 : 수정할 데이터 예: data1 = 'NEW_DESC = 123, NEWS_HEAD = '수정테스트입니다.' , ..... '
# 세번째 인자 : 조건절을 입력 예:cond = "where pred_date = '2018-05-01'"
# 네번째 인자 : 개발계 0, 운영계 1 - 0으로 셋팅한경우 개발계환경으로 처리, 1로 셋팅한 경우 실 운영계 처리
def update_data(table_name, data1, cond, dest) :
    try :
        # 환경정보 체크
        if dest !=0 and dest != 1 :
            print("DB타켓을 확인하세요. 처리불가")
            return False;       
        
         # dictionary 키 수량 체크
        cnt = len(data1)
        if cnt <=0 :
            print("수정 데이터를 확인하세요. 처리불가")
            return False;
        
        # dictionary 키 수량 체크
        cnt = len(cond)
        if cnt <=0 :
            print("조건절을 확인하세요. 처리불가")
            return False;   
        
        # DB 커넥션 처리
        table_name_list = [table_name]
        con = conn(dest, table_name_list)
        table_name = table_name_list[0]
        if con == -1 :
            print("DB접속 실패. 확인 바랍니다.")
            return False;
     
        cur = con.cursor() 

        # 처리시간을 구하기 위하여 시간 저장
        s = time.time()
        sql = f"update {table_name} set {data1} {cond} "
        # 쿼리문 출력
        print(sql)
        cur.execute(sql)
        delcnt = cur.rowcount
        con.commit()
        cur.close()
        
#         print(f"DB update Row 수 및 소요시간 : [{delcnt} row] [{round(time.time()-s,3)} 초]")
       
        return True
    except Exception as e:
        con.rollback()
        cur.close()
#         print(f"update_data() 예상치 못한 에러가 발생하였습니다. : {e}")
        return -1

def select_data(table_name, cond, dest) :
    try :
        # 환경정보 체크
        if dest !=0 and dest != 1 :
            print("DB타켓을 확인하세요. 처리불가")
            return False;       
        
        # dictionary 키 수량 체크

#         cnt = len(cond)
#         if cnt <=0 :
#             print("조건절을 확인하세요. 처리불가")
#             return False;   

        # DB 커넥션 처리
        table_name_list = [table_name]
        con = conn(dest, table_name_list)
        if con == -1 :
            print("DB접속 실패. 확인 바랍니다.")
            return False;
     
        cur = con.cursor(as_dict = True) 

        # 처리시간을 구하기 위하여 시간 저장
        s = time.time()
        sql = f"select * from VS.{table_name} {cond};"
        # 쿼리문 출력
        print(sql)
        cur.execute(sql)
        df = pd.DataFrame(cur.fetchall())
        
        con.close()
        
#         print(f"DB select Row 수 및 소요시간 : [{round(time.time()-s,3)} 초]")
       
        return df
    except Exception as e:
        con.rollback()
        cur.close()
#         print(f"select_data() 예상치 못한 에러가 발생하였습니다. : {e}")
        return -1
