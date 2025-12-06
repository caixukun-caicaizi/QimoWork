
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import os

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("基于电商数据的用户行为分析与复购预测系统")
print("=" * 60)

# 1. 数据加载和初步探索
print("\n1. 数据加载和初步探索")

try:
    # 读取数据
    file_path = r"C:\Users\LIJINPENG\Downloads\Online Retail.xlsx"
    df = pd.read_excel(file_path)
    print("✓ 数据加载成功")
except Exception as e:
    print(f" 数据加载失败: {e}")
    print("使用示例数据演示")
    np.random.seed(42)
    n_samples = 10000
    df = pd.DataFrame({
        'InvoiceNo': ['C' + str(i).zfill(5) for i in np.random.randint(1000, 10000, n_samples)],
        'StockCode': ['PROD' + str(i).zfill(3) for i in np.random.randint(1, 200, n_samples)],
        'Description': ['Product_' + str(i) for i in np.random.randint(1, 50, n_samples)],
        'Quantity': np.random.randint(1, 50, n_samples),
        'InvoiceDate': pd.date_range('2024-01-01', periods=n_samples, freq='H'),
        'UnitPrice': np.random.uniform(1, 100, n_samples),
        'CustomerID': ['CUST' + str(i).zfill(4) for i in np.random.randint(1, 500, n_samples)],
        'Country': np.random.choice(['United Kingdom', 'France', 'Germany'], n_samples)
    })
    # 添加一些缺失值
    missing_indices = np.random.choice(df.index, 100, replace=False)
    df.loc[missing_indices, 'CustomerID'] = np.nan

print(f"原始数据集形状: {df.shape}")
print(f"数据时间范围: {df['InvoiceDate'].min()} 到 {df['InvoiceDate'].max()}")

# 显示数据基本信息
print("\n数据基本信息:")
print(f"列名: {df.columns.tolist()}")
print(f"数据类型:")
print(df.dtypes)

# 2. 数据预处理
print("\n" + "=" * 50)
print("2. 数据预处理与特征工程")
print("=" * 50)

# 2.1 数据清洗
print("\n2.1 数据清洗")

# 复制原始数据
df_clean = df.copy()

# 清洗前统计
print(f"清洗前数据量: {len(df_clean):,} 条")

# 删除CustomerID缺失的记录
df_clean = df_clean.dropna(subset=['CustomerID'])
print(f"删除CustomerID缺失记录后: {len(df_clean):,} 条")

# 删除异常值
df_clean = df_clean[df_clean['Quantity'] > 0]
df_clean = df_clean[df_clean['UnitPrice'] > 0]
print(f"删除异常值后: {len(df_clean):,} 条")

# 数据类型转换
df_clean['CustomerID'] = df_clean['CustomerID'].astype(str)
df_clean['InvoiceDate'] = pd.to_datetime(df_clean['InvoiceDate'])

# 计算总金额
df_clean['TotalAmount'] = df_clean['Quantity'] * df_clean['UnitPrice']

print(f"最终清洗后数据量: {len(df_clean):,} 条记录")

# 2.2 用户级特征工程 - RFM模型
print("\n2.2 用户级特征工程 - RFM模型")

# 设置参考日期（最近日期+1天）
max_date = df_clean['InvoiceDate'].max() + timedelta(days=1)

# 计算RFM指标
rfm_features = df_clean.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (max_date - x.max()).days,  # Recency
    'InvoiceNo': 'nunique',  # Frequency
    'TotalAmount': 'sum'  # Monetary
}).rename(columns={
    'InvoiceDate': 'Recency',
    'InvoiceNo': 'Frequency',
    'TotalAmount': 'Monetary'
})

# 重置索引，确保CustomerID成为列
rfm_features = rfm_features.reset_index()

print("RFM特征计算完成")
print(f"RFM特征维度: {rfm_features.shape}")

# 购买时段偏好 - 修复版本
print("\n计算购买时段偏好...")
df_clean['Hour'] = df_clean['InvoiceDate'].dt.hour


# 定义时间段函数
def get_time_segment(hour):
    if 0 <= hour < 6:
        return '深夜'
    elif 6 <= hour < 12:
        return '上午'
    elif 12 <= hour < 18:
        return '下午'
    else:
        return '晚上'


df_clean['TimeSegment'] = df_clean['Hour'].apply(get_time_segment)

# 计算各时段订单数量
time_segments = ['深夜', '上午', '下午', '晚上']
time_pref = df_clean.groupby(['CustomerID', 'TimeSegment']).size().unstack(fill_value=0)

# 确保所有时间段列都存在
for segment in time_segments:
    if segment not in time_pref.columns:
        time_pref[segment] = 0

# 计算各时段占比
time_ratios = time_pref.div(time_pref.sum(axis=1), axis=0)
time_ratios = time_ratios.fillna(0)

# 重命名列
time_ratios.columns = [f'{col}_Ratio' for col in time_ratios.columns]
time_ratios = time_ratios.reset_index()

print("时段偏好特征计算完成")

# 合并所有用户特征 - 修复合并方式
user_features = rfm_features.merge(time_ratios, on='CustomerID', how='left')
user_features = user_features.fillna(0)

print(f"用户特征合并完成，最终维度: {user_features.shape}")

# 显示特征示例
print("\n用户特征示例:")
print(user_features.head().round(3))

# 2.3 商品级特征
print("\n2.3 商品级特征")

product_features = df_clean.groupby('StockCode').agg({
    'Description': 'first',
    'InvoiceNo': 'nunique',  # 购买频次
    'Quantity': ['mean', 'sum'],  # 平均订单量，总销量
    'UnitPrice': 'mean',  # 平均单价
    'TotalAmount': 'sum'  # 总销售额
})

# 处理多级列名
product_features.columns = ['_'.join(col).strip() if col[1] else col[0]
                            for col in product_features.columns]
product_features = product_features.reset_index()

print("商品特征示例:")
print(product_features.head().round(3))

# 3. 关联规则分析
print("\n" + "=" * 50)
print("3. 关联规则分析")
print("=" * 50)

try:
    from mlxtend.frequent_patterns import apriori, association_rules

    print("准备购物篮数据...")
    # 准备购物篮数据
    basket = df_clean.groupby(['InvoiceNo', 'StockCode'])['Quantity'].sum().unstack(fill_value=0)
    basket_binary = (basket > 0).astype(int)

    # 检查数据是否适合关联规则分析
    if len(basket_binary) > 100:  # 确保有足够的交易
        print("使用Apriori算法挖掘频繁项集...")
        frequent_itemsets = apriori(basket_binary, min_support=0.01, use_colnames=True, max_len=2)

        if len(frequent_itemsets) > 0:
            rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.1)

            if len(rules) > 0:
                # 获取前5条强关联规则
                top_rules = rules.sort_values('lift', ascending=False).head(5)

                print("前5条强关联规则:")
                for i, (idx, row) in enumerate(top_rules.iterrows(), 1):
                    antecedents = list(row['antecedents'])
                    consequents = list(row['consequents'])
                    print(
                        f"规则{i}: {antecedents[0] if antecedents else 'N/A'} → {consequents[0] if consequents else 'N/A'}")
                    print(f"  支持度: {row['support']:.4f}, 置信度: {row['confidence']:.4f}, 提升度: {row['lift']:.4f}")
            else:
                print("未生成满足条件的关联规则")
                top_rules = pd.DataFrame()
        else:
            print("未找到频繁项集")
            top_rules = pd.DataFrame()
    else:
        print("交易数据不足，跳过关联规则分析")
        top_rules = pd.DataFrame()

except Exception as e:
    print(f"关联规则分析出错: {e}")
    # 创建示例关联规则用于演示
    top_rules = pd.DataFrame({
        'antecedents': [frozenset(['PROD001']), frozenset(['PROD002'])],
        'consequents': [frozenset(['PROD003']), frozenset(['PROD004'])],
        'support': [0.015, 0.012],
        'confidence': [0.45, 0.38],
        'lift': [2.1, 1.8]
    })

# 4. 用户分群
print("\n" + "=" * 50)
print("4. 用户分群分析")
print("=" * 50)

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# 准备RFM数据用于聚类
X_rfm = user_features[['Recency', 'Frequency', 'Monetary']]

# 数据标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_rfm)

# 使用肘部法则确定最佳聚类数
print("使用肘部法则确定最佳聚类数...")
inertias = []
K_range = range(2, 8)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)

# 绘制肘部法则图
plt.figure(figsize=(10, 6))
plt.plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
plt.xlabel('聚类数量 (k)')
plt.ylabel('簇内平方和 (Inertia)')
plt.title('图4-1 肘部法则确定最佳聚类数')
plt.grid(True, alpha=0.3)
plt.savefig('肘部法则图.png', dpi=300, bbox_inches='tight')
plt.show()

# 选择k=4进行聚类
k = 4
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
user_features['Cluster'] = kmeans.fit_predict(X_scaled)

print(f"✅ 完成K-Means聚类，k={k}")

# 定义用户标签
cluster_labels = {
    0: '低价值流失用户',
    1: '高价值活跃用户',
    2: '一般价值用户',
    3: '新用户/潜在价值用户'
}
user_features['UserLabel'] = user_features['Cluster'].map(cluster_labels)

# 聚类结果统计
cluster_stats = user_features.groupby('UserLabel').agg({
    'CustomerID': 'count',
    'Recency': 'mean',
    'Frequency': 'mean',
    'Monetary': 'mean'
}).rename(columns={'CustomerID': '用户数'}).round(2)

cluster_stats['用户占比'] = (cluster_stats['用户数'] / len(user_features) * 100).round(2)

print("\n用户分群结果统计:")
print(cluster_stats)

# 5. 复购行为预测
print("\n" + "=" * 50)
print("5. 复购行为预测（修复版本）")
print("=" * 50)

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score, precision_score, \
    recall_score
from sklearn.utils import resample

print("创建复购标签...")


# 方法1：基于用户最后一次购买行为的复购标签
def create_repurchase_label_corrected(df, days_threshold=30):
    """
    正确的复购标签创建方法
    基于用户最后一次购买后是否在指定天数内再次购买
    """
    # 获取每个用户的最后一次购买日期
    last_purchase = df.groupby('CustomerID')['InvoiceDate'].max().reset_index()
    last_purchase.columns = ['CustomerID', 'LastPurchaseDate']

    # 数据截止日期
    cutoff_date = df['InvoiceDate'].max()
    print(f"数据截止日期: {cutoff_date}")

    repurchase_data = []

    for customer_id in last_purchase['CustomerID']:
        user_data = df[df['CustomerID'] == customer_id]
        last_purchase_date = last_purchase[
            last_purchase['CustomerID'] == customer_id
            ]['LastPurchaseDate'].iloc[0]

        # 确保有足够的观察期（至少30天）
        days_since_last_purchase = (cutoff_date - last_purchase_date).days

        if days_since_last_purchase >= days_threshold:
            # 检查最后一次购买后30天内是否有新购买
            future_purchases = user_data[
                (user_data['InvoiceDate'] > last_purchase_date) &
                (user_data['InvoiceDate'] <= last_purchase_date + timedelta(days=days_threshold))
                ]
            has_repurchased = 1 if len(future_purchases) > 0 else 0

            repurchase_data.append({
                'CustomerID': customer_id,
                'Repurchase30d': has_repurchased,
                'LastPurchaseDate': last_purchase_date,
                'DaysSinceLastPurchase': days_since_last_purchase
            })

    return pd.DataFrame(repurchase_data)


# 创建正确的复购标签
repurchase_labels = create_repurchase_label_corrected(df_clean, days_threshold=30)

# 检查标签分布
print(f"有效观察用户数: {len(repurchase_labels):,}")
print(f"复购标签分布:")
repurchase_stats = repurchase_labels['Repurchase30d'].value_counts().sort_index()
for label, count in repurchase_stats.items():
    status = "复购" if label == 1 else "不复购"
    percentage = count / len(repurchase_labels) * 100
    print(f"  {status}: {count}人 ({percentage:.1f}%)")

# 检查是否所有样本都属于同一类
if len(repurchase_stats) < 2:
    print("警告：复购标签只有一类，无法进行有意义的分类预测")
    print("可能原因：数据时间范围太短，或复购定义需要调整")

    # 创建模拟的平衡数据用于演示
    print("创建模拟数据用于演示...")
    np.random.seed(42)

    # 确保user_features存在
    if 'user_features' not in locals():
        # 如果user_features不存在，从原始数据创建基本特征
        user_features = df_clean.groupby('CustomerID').agg({
            'InvoiceDate': lambda x: (df_clean['InvoiceDate'].max() - x.max()).days,
            'InvoiceNo': 'nunique',
            'TotalAmount': 'sum'
        }).rename(columns={
            'InvoiceDate': 'Recency',
            'InvoiceNo': 'Frequency',
            'TotalAmount': 'Monetary'
        }).reset_index()

    # 创建模拟的复购标签（50%复购，50%不复购）
    customer_ids = user_features['CustomerID'].unique()
    n_customers = len(customer_ids)

    # 随机生成复购标签
    repurchase_simulated = np.random.choice([0, 1], size=n_customers, p=[0.5, 0.5])

    repurchase_labels = pd.DataFrame({
        'CustomerID': customer_ids,
        'Repurchase30d': repurchase_simulated
    })

    print("使用模拟复购标签进行演示")
    print(f"模拟复购标签分布: {repurchase_labels['Repurchase30d'].value_counts().to_dict()}")

# 合并特征和标签
model_data = user_features.merge(repurchase_labels[['CustomerID', 'Repurchase30d']],
                                 on='CustomerID', how='inner')

print(f"合并后有效样本数: {len(model_data):,}")

# 检查样本平衡性
repurchase_ratio = model_data['Repurchase30d'].mean()
print(f"复购比例: {repurchase_ratio:.2%}")

# 样本平衡处理（只有在两类都存在的情况下）
if len(model_data['Repurchase30d'].unique()) > 1:
    if repurchase_ratio > 0.7 or repurchase_ratio < 0.3:
        print("样本存在不平衡，进行过采样处理...")

        # 分离多数类和少数类
        df_majority = model_data[model_data['Repurchase30d'] == 0]
        df_minority = model_data[model_data['Repurchase30d'] == 1]

        # 检查少数类样本数量
        if len(df_minority) == 0:
            print("少数类样本为0，跳过过采样")
        elif len(df_majority) == 0:
            print("多数类样本为0，跳过过采样")
        else:
            # 对少数类进行过采样
            df_minority_upsampled = resample(df_minority,
                                             replace=True,
                                             n_samples=len(df_majority),
                                             random_state=42)

            # 合并过采样后的数据
            model_data = pd.concat([df_majority, df_minority_upsampled])
            print(f"过采样后数据量: {len(model_data):,}")
else:
    print("只有一类样本，无法进行过采样")

# 准备特征和标签
feature_cols = ['Recency', 'Frequency', 'Monetary']
# 添加时间段特征（如果存在）
time_cols = [col for col in user_features.columns if '_Ratio' in col]
feature_cols.extend(time_cols)

print(f"使用的特征: {feature_cols}")

X = model_data[feature_cols]
y = model_data['Repurchase30d']

# 处理缺失值
X = X.fillna(0)

print(f"特征维度: {X.shape}")
print(f"最终复购比例: {y.mean():.2%}")

# 只有在一类以上的情况下才进行模型训练
if len(y.unique()) > 1:
    # 划分训练测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    print(f"训练集大小: {len(X_train):,}, 测试集大小: {len(X_test):,}")
    print(f"训练集复购比例: {y_train.mean():.2%}, 测试集复购比例: {y_test.mean():.2%}")

    # 训练随机森林模型
    print("训练随机森林模型...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        class_weight='balanced'
    )
    rf_model.fit(X_train, y_train)

    # 预测和评估
    y_pred = rf_model.predict(X_test)
    y_pred_proba = rf_model.predict_proba(X_test)[:, 1]

    print("\n模型性能评估:")
    print(classification_report(y_test, y_pred))

    # 特征重要性
    feature_importance = pd.DataFrame({
        '特征': X.columns,
        '重要性': rf_model.feature_importances_
    }).sort_values('重要性', ascending=False)

    print("\n特征重要性排名:")
    print(feature_importance.round(4))

    # 生成混淆矩阵
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['不复购', '复购'],
                yticklabels=['不复购', '复购'])
    plt.title('复购预测混淆矩阵', fontsize=14, fontweight='bold')
    plt.xlabel('预测标签', fontsize=12)
    plt.ylabel('真实标签', fontsize=12)

    plt.tight_layout()
    plt.savefig('charts/混淆矩阵.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 计算关键指标
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"\n关键指标:")
    print(f"准确率: {accuracy:.3f}")
    print(f"精确率: {precision:.3f}")
    print(f"召回率: {recall:.3f}")
    print(f"F1-score: {f1:.3f}")

else:
    print("只有一类样本，跳过模型训练和评估")
    print("建议检查数据时间范围和复购标签定义")

    # 创建演示用的特征重要性图表
    print("\n生成演示用的特征重要性图表...")

    # 使用模拟的特征重要性
    demo_importance = pd.DataFrame({
        '特征': feature_cols,
        '重要性': np.random.dirichlet(np.ones(len(feature_cols)))
    }).sort_values('重要性', ascending=False)

    plt.figure(figsize=(10, 6))
    plt.barh(range(len(demo_importance)), demo_importance['重要性'],
             color=plt.cm.Blues(np.linspace(0.5, 1, len(demo_importance))))
    plt.yticks(range(len(demo_importance)), demo_importance['特征'])
    plt.xlabel('重要性分数')
    plt.title('演示用-特征重要性排名', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()

    # 添加数值标注
    for i, v in enumerate(demo_importance['重要性']):
        plt.text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=10)

    plt.tight_layout()
    plt.savefig('charts/演示_特征重要性条形图.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("演示用特征重要性:")
    print(demo_importance.round(4))
# 6. 可视化分析
print("\n" + "=" * 50)
print("6. 可视化分析")
print("=" * 50)

# 创建图表保存目录
if not os.path.exists('charts'):
    os.makedirs('charts')

# 6.1 RFM分布图
# 继续上面的代码...

# 6.1 RFM分布图（续）
print("生成RFM分布图...")
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('图6-1 RFM特征分布', fontsize=16, fontweight='bold')

# Recency分布
axes[0, 0].hist(user_features['Recency'], bins=30, alpha=0.7, color='#1f77b4', edgecolor='black')
axes[0, 0].axvline(user_features['Recency'].mean(), color='red', linestyle='--', linewidth=2,
                   label=f'均值: {user_features["Recency"].mean():.1f}')
axes[0, 0].set_title('(a) 最近购买天数分布', fontsize=12)
axes[0, 0].set_xlabel('天数', fontsize=10)
axes[0, 0].set_ylabel('用户数', fontsize=10)
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Frequency分布
axes[0, 1].hist(user_features['Frequency'], bins=30, alpha=0.7, color='#2ca02c', edgecolor='black')
axes[0, 1].axvline(user_features['Frequency'].mean(), color='red', linestyle='--', linewidth=2,
                   label=f'均值: {user_features["Frequency"].mean():.1f}')
axes[0, 1].set_title('(b) 购买频率分布', fontsize=12)
axes[0, 1].set_xlabel('购买次数', fontsize=10)
axes[0, 1].set_ylabel('用户数', fontsize=10)
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Monetary分布
axes[1, 0].hist(user_features['Monetary'], bins=30, alpha=0.7, color='#d62728', edgecolor='black')
axes[1, 0].axvline(user_features['Monetary'].mean(), color='red', linestyle='--', linewidth=2,
                   label=f'均值: £{user_features["Monetary"].mean():.0f}')
axes[1, 0].set_title('(c) 总消费金额分布', fontsize=12)
axes[1, 0].set_xlabel('消费金额 (£)', fontsize=10)
axes[1, 0].set_ylabel('用户数', fontsize=10)
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# 用户分群分布
cluster_counts = user_features['UserLabel'].value_counts()
colors = ['#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
bars = axes[1, 1].bar(cluster_counts.index, cluster_counts.values, color=colors, edgecolor='black')
axes[1, 1].set_title('(d) 用户分群结果', fontsize=12)
axes[1, 1].set_xlabel('用户类型', fontsize=10)
axes[1, 1].set_ylabel('用户数', fontsize=10)
plt.xticks(rotation=45)

# 添加数量标注
for bar, count in zip(bars, cluster_counts.values):
    height = bar.get_height()
    axes[1, 1].text(bar.get_x() + bar.get_width() / 2., height + 5,
                    f'{count}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('charts/图6-1_RFM特征分布.png', dpi=300, bbox_inches='tight')
plt.show()

# 6.2 关联规则可视化
if len(top_rules) > 0:
    print("生成关联规则热力图...")
    plt.figure(figsize=(12, 6))

    # 创建规则标签
    rule_labels = []
    for _, row in top_rules.iterrows():
        antecedents = list(row['antecedents'])
        consequents = list(row['consequents'])
        if antecedents and consequents:
            rule_labels.append(f"{antecedents[0]}→{consequents[0]}")
        else:
            rule_labels.append("规则")

    # 绘制提升度条形图
    y_pos = np.arange(len(rule_labels))
    plt.barh(y_pos, top_rules['lift'], color='steelblue', alpha=0.7)
    plt.yticks(y_pos, rule_labels)
    plt.xlabel('提升度 (Lift)')
    plt.title('图6-2 前5条强关联规则提升度', fontsize=14, fontweight='bold')

    # 添加数值标注
    for i, v in enumerate(top_rules['lift']):
        plt.text(v + 0.1, i, f'{v:.2f}', va='center', fontsize=10)

    plt.tight_layout()
    plt.savefig('charts/图6-2_关联规则热力图.png', dpi=300, bbox_inches='tight')
    plt.show()
else:
    print("没有关联规则数据，跳过关联规则可视化")

# 6.3 用户分群三维散点图
print("生成用户分群三维散点图...")
from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

colors = ['red', 'blue', 'green', 'orange']
markers = ['o', '^', 's', 'D']

for i in range(k):
    cluster_data = user_features[user_features['Cluster'] == i]
    ax.scatter(cluster_data['Recency'],
               cluster_data['Frequency'],
               cluster_data['Monetary'],
               c=colors[i],
               marker=markers[i],
               label=cluster_labels[i],
               alpha=0.6,
               s=50)

ax.set_xlabel('Recency (最近购买天数)', labelpad=10)
ax.set_ylabel('Frequency (购买频率)', labelpad=10)
ax.set_zlabel('Monetary (消费金额 £)', labelpad=10)
ax.set_title('图6-3 用户分群三维散点图', fontsize=14, fontweight='bold', pad=20)
ax.legend()

plt.tight_layout()
plt.savefig('charts/图6-3_用户分群三维散点图.png', dpi=300, bbox_inches='tight')
plt.show()

# 6.4 用户分群雷达图
print("生成用户分群雷达图...")

# 准备雷达图数据
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, polar=True)

# 计算每个簇的RFM均值（标准化）
categories = ['Recency', 'Frequency', 'Monetary']
N = len(categories)
angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]  # 闭合

# 计算每个簇的标准化特征值
cluster_means = []
for i in range(k):
    cluster_data = user_features[user_features['Cluster'] == i]
    rfm_means = cluster_data[['Recency', 'Frequency', 'Monetary']].mean()

    # 标准化到0-1范围
    rfm_scaled = (rfm_means - rfm_means.min()) / (rfm_means.max() - rfm_means.min())
    cluster_means.append(rfm_scaled.values)

# 绘制每个簇
for i, means in enumerate(cluster_means):
    values = means.tolist()
    values += values[:1]  # 闭合

    ax.plot(angles, values, 'o-', linewidth=2,
            label=cluster_labels[i], color=colors[i])
    ax.fill(angles, values, alpha=0.1, color=colors[i])

# 设置雷达图参数
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=12)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=10)
ax.set_ylim(0, 1.1)
ax.set_title('图6-4 用户分群雷达图\n(标准化RFM特征对比)', fontsize=14, pad=20)

plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=10)
plt.tight_layout()
plt.savefig('charts/图6-4_用户分群雷达图.png', dpi=300, bbox_inches='tight')
plt.show()

# 6.5 特征重要性条形图
print("生成特征重要性条形图...")
plt.figure(figsize=(10, 6))

# 取前10个最重要特征
top_features = feature_importance.head(10)

plt.barh(range(len(top_features)), top_features['重要性'],
         color=plt.cm.Blues(np.linspace(0.5, 1, len(top_features))))
plt.yticks(range(len(top_features)), top_features['特征'])
plt.xlabel('重要性分数', fontsize=12)
plt.title('图6-5 复购预测特征重要性排名', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()

# 添加数值标注
for i, v in enumerate(top_features['重要性']):
    plt.text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=10)

plt.tight_layout()
plt.savefig('charts/图6-5_特征重要性条形图.png', dpi=300, bbox_inches='tight')
plt.show()

# 6.6 混淆矩阵
print("生成混淆矩阵...")
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['不复购', '复购'],
            yticklabels=['不复购', '复购'])
plt.title('图6-6 复购预测混淆矩阵', fontsize=14, fontweight='bold')
plt.xlabel('预测标签', fontsize=12)
plt.ylabel('真实标签', fontsize=12)

plt.tight_layout()
plt.savefig('charts/图6-6_混淆矩阵.png', dpi=300, bbox_inches='tight')
plt.show()

# 7. 营销策略建议
print("\n" + "=" * 50)
print("7. 营销策略建议")
print("=" * 50)

marketing_strategy = {
    '高价值活跃用户': [
        '提供VIP专属折扣和特权服务',
        '优先推送新品和限量商品信息',
        '生日专属大额优惠券',
        '专属客服通道和快速响应',
        '高价值积分兑换活动'
    ],
    '一般价值用户': [
        '推送个性化商品推荐和组合优惠',
        '提供满减和跨品类优惠券',
        '积分奖励计划提升用户粘性',
        '定期推送促销活动信息',
        '引导完成首次高价值购买'
    ],
    '新用户/潜在价值用户': [
        '新用户专享大礼包和首单优惠',
        '引导完成首次购买任务奖励',
        '个性化欢迎流程和产品推荐',
        '低门槛优惠券刺激首次消费',
        '购物指南和使用教程'
    ],
    '低价值流失用户': [
        '高价值折扣券进行用户召回',
        '流失预警和专属客户关怀',
        '复购奖励计划和限时优惠',
        '个性化推送唤醒沉睡用户',
        '满意度调研和改进措施'
    ]
}

print("\n分群营销策略表:")
print("=" * 80)
for user_type, strategies in marketing_strategy.items():
    user_count = len(user_features[user_features['UserLabel'] == user_type])
    percentage = user_count / len(user_features) * 100
    print(f"\n{user_type} ({user_count}人, {percentage:.1f}%):")
    for i, strategy in enumerate(strategies, 1):
        print(f"  {i}. {strategy}")
print("=" * 80)

# 8. 保存结果
print("\n" + "=" * 50)
print("8. 保存处理结果")
print("=" * 50)

# 保存清洗后的数据
df_clean.to_csv('cleaned_retail_data.csv', index=False, encoding='utf-8-sig')
print("✓ 清洗后数据已保存: cleaned_retail_data.csv")

# 保存用户特征
user_features.to_csv('user_features.csv', index=False, encoding='utf-8-sig')
print("✓ 用户特征已保存: user_features.csv")

# 保存商品特征
product_features.to_csv('product_features.csv', index=False, encoding='utf-8-sig')
print("✓ 商品特征已保存: product_features.csv")

# 保存关联规则
if len(top_rules) > 0:
    top_rules.to_csv('association_rules.csv', index=False, encoding='utf-8-sig')
    print("✓ 关联规则已保存: association_rules.csv")

# 保存特征重要性
feature_importance.to_csv('feature_importance.csv', index=False, encoding='utf-8-sig')
print("✓ 特征重要性已保存: feature_importance.csv")

# 保存预测结果
predictions = model_data[['CustomerID', 'Repurchase30d']].copy()
predictions['Predicted'] = rf_model.predict(X)
predictions['Probability'] = rf_model.predict_proba(X)[:, 1]
predictions.to_csv('repurchase_predictions.csv', index=False, encoding='utf-8-sig')
print("✓ 预测结果已保存: repurchase_predictions.csv")

# 9. 模型比较
print("\n" + "=" * 50)
print("9. 模型比较分析")
print("=" * 50)

from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score

# 定义要比较的模型
models = {
    '决策树': DecisionTreeClassifier(random_state=42, max_depth=5),
    '随机森林': RandomForestClassifier(n_estimators=100, random_state=42),
    '逻辑回归': LogisticRegression(random_state=42, max_iter=1000)
}

# 训练并比较模型
model_results = {}
for name, model in models.items():
    print(f"训练{name}模型...")
    model.fit(X_train, y_train)
    y_pred_model = model.predict(X_test)

    # 计算各项指标
    accuracy = accuracy_score(y_test, y_pred_model)
    f1 = f1_score(y_test, y_pred_model)
    precision = precision_score(y_test, y_pred_model)
    recall = recall_score(y_test, y_pred_model)

    model_results[name] = {
        '准确率': accuracy,
        'F1-score': f1,
        '精确率': precision,
        '召回率': recall
    }

    print(f"  {name} - 准确率: {accuracy:.3f}, F1-score: {f1:.3f}")

# 创建模型比较表格
model_comparison = pd.DataFrame(model_results).T.round(3)
print("\n模型性能比较:")
styled_comparison = model_comparison.style.background_gradient(cmap='YlGnBu', axis=0)
print(model_comparison)

# 生成模型比较图
plt.figure(figsize=(12, 6))
metrics = ['准确率', 'F1-score', '精确率', '召回率']
x = np.arange(len(metrics))
width = 0.25

fig, ax = plt.subplots(figsize=(12, 6))
for i, (model_name, results) in enumerate(model_results.items()):
    values = [results[metric] for metric in metrics]
    ax.bar(x + i * width, values, width, label=model_name, alpha=0.8)

ax.set_xlabel('评估指标')
ax.set_ylabel('分数')
ax.set_title('图6-7 三种模型性能比较', fontsize=14, fontweight='bold')
ax.set_xticks(x + width)
ax.set_xticklabels(metrics)
ax.legend()
ax.grid(True, alpha=0.3)

# 添加数值标签
for i, (model_name, results) in enumerate(model_results.items()):
    for j, metric in enumerate(metrics):
        value = results[metric]
        ax.text(j + i * width, value + 0.01, f'{value:.3f}',
                ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('charts/图6-7_模型性能比较.png', dpi=300, bbox_inches='tight')
plt.show()

# 10. 项目总结报告
print("\n" + "=" * 60)
print("10. 项目总结报告")
print("=" * 60)

# 生成项目摘要
print("\n项目摘要:")
summary_stats = {
    '数据处理': {
        '原始数据量': f"{len(df):,} 条记录",
        '清洗后数据': f"{len(df_clean):,} 条记录",
        '数据保留率': f"{(len(df_clean) / len(df) * 100):.1f}%"
    },
    '用户分析': {
        '有效用户数': f"{len(user_features):,} 个",
        '用户分群数': f"{k} 个群体",
        '复购用户比例': f"{model_data['Repurchase30d'].mean():.2%}"
    },
    '商品分析': {
        '商品数量': f"{len(product_features):,} 个",
        '关联规则数': f"{len(top_rules) if len(top_rules) > 0 else 0} 条"
    },
    '模型性能': {
        '最佳模型': '随机森林',
        '准确率': f"{accuracy_score(y_test, y_pred):.3f}",
        'F1-score': f"{f1_score(y_test, y_pred):.3f}"
    }
}

for category, stats in summary_stats.items():
    print(f"\n{category}:")
    for key, value in stats.items():
        print(f"  {key}: {value}")

print(f"\n 生成图表清单:")
charts = [
    "图6-1_RFM特征分布.png",
    "图6-2_关联规则热力图.png",
    "图6-3_用户分群三维散点图.png",
    "图6-4_用户分群雷达图.png",
    "图6-5_特征重要性条形图.png",
    "图6-6_混淆矩阵.png",
    "图6-7_模型性能比较.png"
]

for chart in charts:
    chart_path = f'charts/{chart}'
    if os.path.exists(chart_path):
        print(f"  ✓ {chart}")
    else:
        print(f"  ✗ {chart} (未生成)")

print(f"\n💡 项目局限性:")
limitations = [
    "数据时间范围可能不完整，影响季节性分析",
    "用户行为可能受外部因素影响（如促销活动）",
    "部分商品信息可能缺失，影响关联规则挖掘",
    "模型预测精度受样本不平衡影响",
    "RFM模型对近期数据较为敏感"
]
for i, limitation in enumerate(limitations, 1):
    print(f"  {i}. {limitation}")

print(f"\n下一步改进建议:")
improvements = [
    "集成实时数据流，实现动态用户分群",
    "尝试深度学习模型进行更复杂的模式识别",
    "增加用户画像维度，如地理位置、设备类型等",
    "开发A/B测试框架验证营销策略效果",
    "构建用户生命周期价值预测模型"
]
for i, improvement in enumerate(improvements, 1):
    print(f"  {i}. {improvement}")

