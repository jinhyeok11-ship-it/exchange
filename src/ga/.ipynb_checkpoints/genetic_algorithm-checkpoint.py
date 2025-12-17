import numpy as np
import pandas as pd
import random
import copy
from tqdm import tqdm
from sklearn import metrics as sk


"""
0. generate_initial_population: 샘플 수만큼 population 랜덤 샘플링
1. evaluate_population: 샘플별로 성능을 평가
"""


def random_rule_df(varmeta, roc_df, adx_df):
    
    """
    roc랑 adx best를 합쳐놓고 카테고리별 상위 변수 하나씩 추출
    """
    
    ## n일대비 변화율이 k% 이상일 경우 True
    roc_cat_df = pd.merge(roc_df, varmeta[['COL_NAME', 'FILTER_NAME', 'CATEGORY']], how='left', left_on='col', right_on='COL_NAME')
    random_roc = pd.DataFrame(columns=roc_cat_df.columns.tolist())
    for cat in roc_cat_df['CATEGORY'].unique().tolist():
        tmp_ = roc_cat_df[roc_cat_df['CATEGORY']==cat].sample(1).reset_index(drop=True)
        random_roc = pd.concat([random_roc, tmp_], ignore_index=True)
    random_roc['source'] = 'roc'
    
    ## ADX(n, m)을 만족하면 True
    adx_cat_df = pd.merge(adx_df, varmeta[['FILTER_NAME', 'COL_NAME', 'CATEGORY']], how='left', left_on='col', right_on=['FILTER_NAME'])
    random_adx = pd.DataFrame(columns=adx_cat_df.columns.tolist())
    for cat in adx_cat_df['CATEGORY'].unique().tolist():
        tmp_ = adx_cat_df[adx_cat_df['CATEGORY']==cat].sample(1).reset_index(drop=True)
        random_adx = pd.concat([random_adx, tmp_], ignore_index=True)
    random_adx['source'] = 'adx'
    
    random_tmp = pd.concat([random_roc, random_adx], axis=0)    
    random_rule = pd.DataFrame(columns=random_tmp.columns.tolist())
    for cat in random_tmp['CATEGORY'].unique().tolist():
        tmp_ = random_tmp[random_tmp['CATEGORY']==cat].sample(1).reset_index(drop=True)
        random_rule = pd.concat([random_rule, tmp_], ignore_index=True)
    
    return random_rule


def generate_initial_population(category_list, varmeta, roc_df, adx_df, num_samples=100):
    ## 카테고리 중에서 사용할 지 말지 설정 (사용=1, 미상용=0)
    ## category_list = ['시장', '환율', '원자재', '금융상품', '금리', '채권', '외환', '미국경제', '한국경제']
    
    ## 카테고리 중에서 통과된 규칙이 없다면? -> population 빈 칸으로 둔다.
    if len(category_list) == 0:
        population = []
        
    ## 통과된 규칙이 있다면?
    else:
        population = []
        for _ in range(num_samples):    
            params = {}

            ## 컬럼 사용여부 0 또는 1로 태깅
            key_list = []
            while len(key_list) == 0:
                for key in category_list:          
                    params[key] = np.random.choice([0, 1])

                for key, value in params.items():
                    if value == 1:
                        key_list += [key]            

            ## n은 1개 ~ 규칙 최대갯수까지 중에서 랜덤 선택
            params['n'] = np.random.choice(range(1, 11))
            # params['n'] = np.random.choice(range(3, 11))
            params['random_rule'] = random_rule_df(varmeta, roc_df, adx_df)
            population.append(params)
            
    return population

def evaluate_population(population, category_list):

    pop_with_perform = copy.deepcopy(population)

    for it, pop in enumerate(pop_with_perform):        
        
        tmp = pop['rule_y_hat']
        
        ## 활용할 변수 골라내기(value가 1인 key)
        key_list = []
        for key, value in pop.items():
            if key in ['환율', '원자재', '시장', '금리', '채권', '금융상품', '외환', '미국경제']:
                if value == 1:
                    key_list += [key]

        ## ★매도여부 태깅: 규칙 중 1개 이상 만족하면, 상승으로 판단
        tmp['synthesis_y_hat'] = np.where(tmp[key_list].sum(axis=1) >= 1, True, False)

        ## 이후 f1_score가 가장 높은 population 선택 -> precision이 가장 높은 population 선택할 때 사용
        if  tmp['synthesis_y_hat'].sum() == 0:
            pop['precision'] = 0
            pop['f1_score'] = 0
        else:
            precision = sk.precision_score(tmp['y_true'], tmp['synthesis_y_hat'])
            f1_score = sk.f1_score(tmp['y_true'], tmp['synthesis_y_hat'])
            pop['precision'] = np.round(precision, 6)
            pop['f1_score'] = np.round(f1_score, 6)

    sorted_pop_with_perform = sorted(pop_with_perform, key=lambda x: (x['f1_score'], x['precision']), reverse=True)

    return sorted_pop_with_perform


def today_evaluate_population(population):

    pop = population[0]
    tmp = pop['rule_y_hat'].copy(deep=True)
    
    ## 활용할 변수 골라내기(value가 1인 key)
    key_list = []
    for key, value in pop.items():
        if key in ['환율', '원자재', '시장', '금리', '채권', '금융상품', '외환', '미국경제']:
            if value == 1:
                key_list += [key]

    ## ★매도여부 태깅: 규칙 중 1개 이상 만족하면, 상승으로 판단
    tmp['synthesis_y_hat'] = np.where(tmp[key_list].sum(axis=1) >= 1, True, False)
    
    today_result = tmp[key_list + ['synthesis_y_hat']]

    return today_result


## Selection, Crossover, Mutation
def generate_new_population(arg_population, population_size, mutation_rate, elite_size, category_list, varmeta, roc_df, adx_df):
    ## New Population    
    new_population = arg_population[:elite_size]
    new_population = [{key:value for key, value in pop.items() if key not in ['f1_score', 'precision', 'rule_y_hat']} for pop in new_population]
    while len(new_population) < population_size:
        ## selection(k=3)
        parents = selection(arg_population, 3)
        ## crossover
        child = crossover(parents[0], parents[1], category_list)
        ## mutation
        child = mutation(child, mutation_rate, category_list, varmeta, roc_df, adx_df)
        new_population.append(child) 

    return new_population


# selection: 룰렛휠 기반으로 2개 선택하기 (k는 선택비용 배수)
def selection(arg_population, k):

    population = copy.deepcopy(arg_population)
    
    score_list = [x['f1_score'] for x in population]           # ★ f1_score 기반의 평가
    min_score = min(score_list) * 2 + 0.000001                 # min_score가 0이 되는 것을 방지
    cost_list = [1/(x + abs(min_score)) for x in score_list]   # cost = 선택비용, score가 높을수록 선택 비용이 작아짐
    best_cost = min(cost_list)                                 # best_cost = 비용이 가장 작은 수
    worst_cost = max(cost_list)                                # worst_cost = 비용이 가장 큰 수
    quality_list = (np.array(worst_cost) - np.array(cost_list)) + (np.array(worst_cost) - np.array(best_cost)) / (k-1)  ## worst 선택 비용이 best 선택 비용의 k배가 되도록 scaling
    # print(f"Best cost의 적합도는 Worst cost의 적합도의 {quality_list.max() / quality_list.min()}배 입니다.")
    
    ## qulity에 비례하도록 선택 확률을 배정함
    if sum(quality_list) == 0:
        probability_list = [1 / len(quality_list)] * len(quality_list)
    elif np.isnan(quality_list).sum() > 0:
        probability_list = [1 / len(quality_list)] * len(quality_list)
    else:
        probability_list = quality_list / sum(quality_list)
    
    ## 선택 확률에 따라 룰렛휠로 2개 선택
    parents = copy.deepcopy(np.random.choice(a=population, size=2, p=probability_list).tolist())
    parents = [{key:value for key, value in pop.items() if key not in ['f1_score', 'precision', 'rule_y_hat']} for pop in parents]
    return parents


def crossover(parent1, parent2, category_list):
    crossover_point = random.randint(1, len(parent1))
    
    ## Perform crossover between parent1 and parent2
    child1_list = list(parent1.items())[:crossover_point]
    child2_list = list(parent2.items())[crossover_point:]
    child_list = child1_list + child2_list
    child = {**dict(child_list)}
    
    crossover_point2 = random.randint(0, len(category_list))

    parent1_random_rule = parent1['random_rule']
    parent1_random_rule = parent1_random_rule[parent1_random_rule['CATEGORY'].isin(category_list[:crossover_point2])]

    parent2_random_rule = parent2['random_rule']
    parent2_random_rule = parent2_random_rule[parent2_random_rule['CATEGORY'].isin(category_list[crossover_point2:])]

    child_random_rule = pd.concat([parent1_random_rule, parent2_random_rule], axis=0)

    child['random_rule'] = child_random_rule.reset_index(drop=True)
    return child



def mutation(child, mutation_rate, category_list, varmeta, roc_df, adx_df):
    mutated_child = copy.deepcopy(child)
    ## 맨 마지막 값인 n은 mutation 대상이 아님
    if random.random() < mutation_rate:
        # print(mutated_child)
        mutated_child = generate_initial_population(category_list, varmeta, roc_df, adx_df, num_samples=1)[0]
    return mutated_child






































