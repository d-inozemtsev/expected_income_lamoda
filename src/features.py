import gc

import numpy as np
import pandas as pd


def build_order_table(orders):
    return orders.groupby('order_id', as_index=False).agg(
        customer_id=('customer_id', 'first'),
        order_date=('order_date', 'first'),
        n_items=('product_id', 'size')
    )


def build_target(orders):
    return orders.groupby('order_id')['shipped'].mean()


def build_basket_features(orders, products, order_df):
    basket_items = orders[['order_id', 'product_id']].merge(
        products[['product_id', 'category', 'category2', 'brand']],
        on='product_id', how='left', validate='many_to_one'
    )

    # Доли товаров каждой категории
    category_shares = pd.crosstab(
        index=basket_items['order_id'],
        columns=basket_items['category'].fillna('UNKNOWN'),
        normalize='index'
    )

    category_shares.columns = ['share_' + category.lower().replace(' & ', '_') for category in category_shares.columns]

    category_features = [
        'share_accessories', 'share_clothes', 'share_food',
        'share_footwear', 'share_home', 'share_perfume_beauty', 'share_toys'
    ]

    category_shares = category_shares.reindex(columns=category_features, fill_value=0)
    model_df = order_df.merge(category_shares, on='order_id', how='left')

    # Скидки и лояльность
    by_order = orders.groupby('order_id')

    promo_stats = by_order.agg(
        avg_loyalty=('loyalty_percent', 'mean'),
        median_loyalty=('loyalty_percent', 'median'),
        min_loyalty=('loyalty_percent', 'min'),
        max_loyalty=('loyalty_percent', 'max'),
        avg_discount=('discount_percent', 'mean')
    )

    for name in promo_stats.columns:
        model_df[name] = model_df['order_id'].map(promo_stats[name])

    # Ценовые характеристики заказа
    price_by_order = by_order.agg(
        avg_price=('product_price', 'mean'),
        median_price=('product_price', 'median'),
        min_price=('product_price', 'min'),
        max_item_price=('product_price', 'max'),
        price_sum=('product_price', 'sum')
    )

    price_by_order['std_price'] = by_order['product_price'].std(ddof=0)
    price_by_order['max_price_share'] = (price_by_order['max_item_price'] / price_by_order['price_sum'].replace(0, np.nan)).fillna(0)

    price_features = ['avg_price', 'median_price', 'min_price', 'max_item_price', 'std_price', 'max_price_share']

    for name in price_features:
        model_df[name] = model_df['order_id'].map(price_by_order[name])

    # Количество различных категорий и подкатегорий
    diversity_by_order = basket_items.groupby('order_id').agg(
        n_categories=('category', 'nunique'),
        n_subcategories=('category2', 'nunique')
    )

    for name in diversity_by_order.columns:
        model_df[name] = model_df['order_id'].map(diversity_by_order[name])

    # Доли популярных подкатегорий
    popular_subcategories = {
        'DRESSES': 'share_dresses',
        'SOCKS & TIGHTS': 'share_socks_tights',
        'UNDERWEAR': 'share_underwear',
        'JEANS': 'share_jeans',
        'TEE-SHIRTS & POLOS': 'share_tee_shirts_polos',
        'SPORT SHOES': 'share_sport_shoes'
    }

    for subcategory, name in popular_subcategories.items():
        is_subcategory = basket_items['category2'].eq(subcategory).fillna(False)
        share_by_order = is_subcategory.groupby(basket_items['order_id']).mean()
        model_df[name] = model_df['order_id'].map(share_by_order)

    # Доли отдельных брендов
    selected_brands = ['brand_4432', 'brand_3246']

    for brand in selected_brands:
        is_brand = basket_items['brand'].eq(brand).fillna(False)
        share_by_order = is_brand.groupby(basket_items['order_id']).mean()
        model_df[f'share_{brand}'] = model_df['order_id'].map(share_by_order)

    return model_df


def totals_at(history_dates, daily, columns, days_back=0):
    dates = history_dates[['order_id', 'customer_id', 'cutoff']].copy()
    dates['cutoff'] -= pd.Timedelta(days=days_back)

    matched = pd.merge_asof(
        dates.sort_values('cutoff'),
        daily.sort_values('order_date'),
        left_on='cutoff',
        right_on='order_date',
        by='customer_id',
        direction='backward'
    )

    return matched.set_index('order_id')[columns].fillna(0)


def build_customer_features(orders, model_df):
    window_days = [14, 30, 90, 365]

    # Используем только заказы с известными результатами выкупа
    target_stats = orders.groupby('order_id')['shipped'].agg(['mean', 'count', 'size'])
    known_target = target_stats.loc[target_stats['count'] == target_stats['size'], 'mean']

    order_df = model_df[['order_id', 'customer_id', 'order_date']].copy()
    order_df['buy_rate'] = order_df['order_id'].map(known_target)
    past_orders = order_df.dropna(subset=['buy_rate']).copy()

    # Последняя разрешённая дата истории для каждого заказа
    history_dates = order_df[['order_id', 'customer_id', 'order_date']].copy()
    history_dates['cutoff'] = (history_dates['order_date'] - pd.Timedelta(days=14)).astype('datetime64[ns]')

    # Средний выкуп и количество заказов
    daily = past_orders.groupby(['customer_id', 'order_date'], as_index=False).agg(
        total_orders=('buy_rate', 'size'),
        total_buy_rate=('buy_rate', 'sum')
    )

    daily['order_date'] = daily['order_date'].astype('datetime64[ns]')
    daily = daily.sort_values(['customer_id', 'order_date'])

    columns = ['total_orders', 'total_buy_rate']
    daily[columns] = daily.groupby('customer_id')[columns].cumsum()

    at_cutoff = totals_at(history_dates, daily, columns)

    mean_buy_rate = at_cutoff['total_buy_rate'] / at_cutoff['total_orders'].where(at_cutoff['total_orders'] > 0)
    model_df['customer_past_buy_rate'] = model_df['order_id'].map(mean_buy_rate)

    # Количество заказов и средний выкуп по окнам
    for days in window_days:
        recent = at_cutoff - totals_at(history_dates, daily, columns, days)

        count = recent['total_orders'].astype(int)
        mean_buy_rate = recent['total_buy_rate'] / count.where(count > 0)

        model_df[f'customer_orders_{days}d'] = model_df['order_id'].map(count)
        model_df[f'customer_buy_rate_{days}d'] = model_df['order_id'].map(mean_buy_rate)

    # Полный, частичный и нулевой выкуп
    buyout = past_orders.copy()

    buyout['full'] = buyout['buy_rate'] == 1
    buyout['partial'] = (buyout['buy_rate'] > 0) & (buyout['buy_rate'] < 1)
    buyout['zero'] = buyout['buy_rate'] == 0

    buyout_types = ['full', 'partial', 'zero']
    daily_buyout = buyout.groupby(['customer_id', 'order_date'])[buyout_types].sum().reset_index()

    daily_buyout['order_date'] = daily_buyout['order_date'].astype('datetime64[ns]')
    daily_buyout = daily_buyout.sort_values(['customer_id', 'order_date'])
    daily_buyout[buyout_types] = daily_buyout.groupby('customer_id')[buyout_types].cumsum()

    counts_at_cutoff = totals_at(history_dates, daily_buyout, buyout_types)

    for period in ['all', 14, 30, 90]:
        if period == 'all':
            counts = counts_at_cutoff
            suffix = 'all'
        else:
            counts = counts_at_cutoff - totals_at(history_dates, daily_buyout, buyout_types, period)
            suffix = f'{period}d'

        total_orders = counts[buyout_types].sum(axis=1)

        for kind in buyout_types:
            if period == 90 and kind != 'full':
                continue

            name = f'customer_{kind}_buyout_share_{suffix}'
            share = counts[kind] / total_orders.where(total_orders > 0)
            model_df[name] = model_df['order_id'].map(share)

    # Выкуп по товарным позициям
    known_items = orders.loc[orders['order_id'].isin(known_target.index)]

    daily_items = known_items.groupby(['customer_id', 'order_date'], as_index=False).agg(
        n_items=('shipped', 'size'),
        n_bought=('shipped', 'sum')
    )

    daily_items['order_date'] = daily_items['order_date'].astype('datetime64[ns]')
    daily_items = daily_items.sort_values(['customer_id', 'order_date'])

    count_columns = ['n_items', 'n_bought']
    daily_items[count_columns] = daily_items.groupby('customer_id')[count_columns].cumsum()

    at_cutoff = totals_at(history_dates, daily_items, count_columns)

    for period in ['all'] + window_days:
        if period == 'all':
            counts = at_cutoff
            suffix = 'all'
        else:
            counts = at_cutoff - totals_at(history_dates, daily_items, count_columns, period)
            suffix = f'{period}d'

        item_rate = counts['n_bought'] / counts['n_items'].where(counts['n_items'] > 0)
        model_df[f'customer_item_buy_rate_{suffix}'] = model_df['order_id'].map(item_rate)

    return model_df


def history_counts_at(query, daily, days_back):
    lookup = query.copy()
    lookup['cutoff'] = lookup['day'] - pd.Timedelta(days=days_back)

    matched = pd.merge_asof(
        lookup.sort_values('cutoff', kind='stable'),
        daily.rename(columns={'day': 'known_day'}).sort_values('known_day', kind='stable'),
        by='key', left_on='cutoff', right_on='known_day', direction='backward'
    )

    return matched.sort_values('row')[['n', 'k']].reset_index(drop=True).fillna(0)


def position_history(research_items, platform_buy_rate, keys, windows, include_all=False):
    if len(keys) == 1:
        key = pd.factorize(research_items[keys[0]], sort=False)[0].astype('int32')
    else:
        key = research_items.groupby(keys, sort=False, dropna=False, observed=True).ngroup().to_numpy(dtype='int32')

    positions = pd.DataFrame({
        'key': key, 'day': research_items['day'], 'shipped': research_items['shipped']
    })

    daily = positions.groupby(['key', 'day'], sort=False, observed=True).agg(
        n=('shipped', 'count'),
        k=('shipped', 'sum')
    ).reset_index().sort_values(['key', 'day'], kind='stable').reset_index(drop=True)

    daily[['n', 'k']] = daily.groupby('key', sort=False)[['n', 'k']].cumsum()
    daily['row'] = np.arange(len(daily), dtype='int32')

    query = daily[['key', 'day', 'row']]

    mapping = positions[['key', 'day']].merge(
        query, on=['key', 'day'], how='left', validate='many_to_one'
    )['row'].to_numpy(dtype='int32')

    at_cutoff = history_counts_at(query, daily[['key', 'day', 'n', 'k']], 14)
    prior = daily['day'].map(platform_buy_rate).to_numpy()

    result = pd.DataFrame({'order_id': research_items['order_id'].to_numpy()})
    periods = (['all'] if include_all else []) + list(windows)

    for period in periods:
        if period == 'all':
            counts = at_cutoff
            suffix = 'all'
        else:
            before_window = history_counts_at(query, daily[['key', 'day', 'n', 'k']], 14 + period)
            counts = at_cutoff - before_window
            suffix = f'{period}d'

        n = counts['n'].to_numpy()
        k = counts['k'].to_numpy()
        rate = np.divide(k, n, out=np.full(len(n), np.nan), where=n > 0)
        smooth = (k + 20 * prior) / (n + 20)

        result[f'rate_{suffix}'] = rate.astype('float32')[mapping]
        result[f'count_{suffix}'] = n.astype('float32')[mapping]
        result[f'smooth_{suffix}'] = smooth.astype('float32')[mapping]
        result[f'cold_{suffix}'] = (n == 0).astype('float32')[mapping]

    return result


def build_product_history_features(orders, products, model_df):

    product_meta = products[['product_id', 'brand', 'category', 'category2']].copy()

    for col in ['brand', 'category', 'category2']:
        product_meta[col] = pd.factorize(product_meta[col], sort=False)[0].astype('int32')

    research_items = orders[['order_id', 'customer_id', 'order_date', 'product_id', 'shipped']].merge(
        product_meta, on='product_id', how='left', validate='many_to_one'
    )

    for col in ['brand', 'category', 'category2']:
        research_items[col] = research_items[col].fillna(-1).astype('int32')

    research_items['day'] = pd.to_datetime(research_items.pop('order_date')).dt.normalize().astype('datetime64[ns]')
    research_items['shipped'] = research_items['shipped'].astype('float32')

    new_features = pd.DataFrame(index=model_df['order_id'])
    new_features.index.name = 'order_id'

    # Глобальный исторический buy rate для сглаживания
    platform_daily = research_items.groupby('day', sort=True).agg(
        n=('shipped', 'count'), k=('shipped', 'sum')
    ).cumsum().reset_index()

    platform_dates = pd.DataFrame({'day': sorted(research_items['day'].unique())})
    platform_dates['cutoff'] = platform_dates['day'] - pd.Timedelta(days=14)

    platform_known = pd.merge_asof(
        platform_dates,
        platform_daily.rename(columns={'day': 'known_day'}),
        left_on='cutoff', right_on='known_day', direction='backward'
    ).set_index('day')

    platform_buy_rate = (platform_known['k'] / platform_known['n'].where(platform_known['n'] > 0)).fillna(0.5)

    # История товара
    product_history = position_history(research_items, platform_buy_rate, ['product_id'], [30, 90], include_all=True)
    product_history_by_order = product_history.groupby('order_id', sort=False)

    new_features['product_buy_rate_mean'] = product_history_by_order['rate_all'].mean()
    new_features['product_buy_rate_min'] = product_history_by_order['rate_all'].min()
    new_features['product_buy_rate_max'] = product_history_by_order['rate_all'].max()
    new_features['product_hist_count_mean'] = product_history_by_order['count_all'].mean()
    new_features['product_hist_count_min'] = product_history_by_order['count_all'].min()
    new_features['product_buy_rate_smooth_mean'] = product_history_by_order['smooth_all'].mean()
    new_features['product_buy_rate_smooth_min'] = product_history_by_order['smooth_all'].min()
    new_features['product_buy_rate_smooth_max'] = product_history_by_order['smooth_all'].max()
    new_features['product_cold_share'] = product_history_by_order['cold_all'].mean()

    new_features['product_buy_rate_30d_mean'] = product_history_by_order['rate_30d'].mean()
    new_features['product_hist_count_30d_mean'] = product_history_by_order['count_30d'].mean()
    new_features['product_buy_rate_smooth_30d_mean'] = product_history_by_order['smooth_30d'].mean()
    new_features['product_cold_share_30d'] = product_history_by_order['cold_30d'].mean()

    new_features['product_buy_rate_90d_mean'] = product_history_by_order['rate_90d'].mean()
    new_features['product_hist_count_90d_mean'] = product_history_by_order['count_90d'].mean()
    new_features['product_buy_rate_smooth_90d_mean'] = product_history_by_order['smooth_90d'].mean()
    new_features['product_cold_share_90d'] = product_history_by_order['cold_90d'].mean()

    del product_history_by_order, product_history
    gc.collect()
    print('история товаров')

    # История бренда
    brand_history = position_history(research_items, platform_buy_rate, ['brand'], [30], include_all=True)
    brand_history_by_order = brand_history.groupby('order_id', sort=False)

    new_features['brand_buy_rate_mean'] = brand_history_by_order['rate_all'].mean()
    new_features['brand_buy_rate_min'] = brand_history_by_order['rate_all'].min()
    new_features['brand_buy_rate_max'] = brand_history_by_order['rate_all'].max()
    new_features['brand_hist_count_mean'] = brand_history_by_order['count_all'].mean()
    new_features['brand_hist_count_min'] = brand_history_by_order['count_all'].min()
    new_features['brand_buy_rate_smooth_mean'] = brand_history_by_order['smooth_all'].mean()
    new_features['brand_buy_rate_smooth_min'] = brand_history_by_order['smooth_all'].min()
    new_features['brand_buy_rate_smooth_max'] = brand_history_by_order['smooth_all'].max()
    new_features['brand_cold_share'] = brand_history_by_order['cold_all'].mean()

    new_features['brand_buy_rate_30d_mean'] = brand_history_by_order['rate_30d'].mean()
    new_features['brand_hist_count_30d_mean'] = brand_history_by_order['count_30d'].mean()
    new_features['brand_buy_rate_smooth_30d_mean'] = brand_history_by_order['smooth_30d'].mean()
    new_features['brand_cold_share_30d'] = brand_history_by_order['cold_30d'].mean()

    del brand_history_by_order, brand_history
    gc.collect()
    print('история брендов')

    # История категории
    category_history = position_history(research_items, platform_buy_rate, ['category'], [7, 90], include_all=False)
    category_history_by_order = category_history.groupby('order_id', sort=False)

    new_features['category_buy_rate_7d_mean'] = category_history_by_order['rate_7d'].mean()
    new_features['category_hist_count_7d_mean'] = category_history_by_order['count_7d'].mean()
    new_features['category_buy_rate_smooth_7d_mean'] = category_history_by_order['smooth_7d'].mean()
    new_features['category_cold_share_7d'] = category_history_by_order['cold_7d'].mean()

    new_features['category_buy_rate_90d_mean'] = category_history_by_order['rate_90d'].mean()
    new_features['category_hist_count_90d_mean'] = category_history_by_order['count_90d'].mean()
    new_features['category_buy_rate_smooth_90d_mean'] = category_history_by_order['smooth_90d'].mean()
    new_features['category_cold_share_90d'] = category_history_by_order['cold_90d'].mean()

    del category_history_by_order, category_history
    gc.collect()
    print('история категорий')

    # История клиента по категории
    customer_category_history = position_history(research_items, platform_buy_rate, ['customer_id', 'category'], [90], include_all=False)
    customer_category_history_by_order = customer_category_history.groupby('order_id', sort=False)

    new_features['customer_category_buy_rate_90d_mean'] = customer_category_history_by_order['rate_90d'].mean()
    new_features['customer_category_hist_count_90d_mean'] = customer_category_history_by_order['count_90d'].mean()
    new_features['customer_category_buy_rate_smooth_90d_mean'] = customer_category_history_by_order['smooth_90d'].mean()
    new_features['customer_category_cold_share_90d'] = customer_category_history_by_order['cold_90d'].mean()

    del customer_category_history_by_order, customer_category_history
    gc.collect()
    print('история клиентов по категориям')

    # Концентрация корзины (HHI)
    research_basket_size = research_items.groupby('order_id').size()

    for col in ['product_id', 'brand', 'category', 'category2']:
        counts = research_items.groupby(['order_id', col], observed=True, dropna=False).size()
        shares = counts / counts.index.get_level_values('order_id').map(research_basket_size).to_numpy()
        new_features[f'basket_{col}_hhi'] = shares.pow(2).groupby(level=0).sum()

    print('концентрация корзины')

    return model_df.join(new_features, on='order_id', validate='one_to_one')


def build_features(orders, products):
    order_df = build_order_table(orders)

    model_df = build_basket_features(orders, products, order_df)
    print('признаки корзины')

    model_df = build_customer_features(orders, model_df)
    print('история клиента')

    model_df = build_product_history_features(orders, products, model_df)
    print('все признаки готовы')

    feature_names = [col for col in model_df.columns if col not in ['order_id', 'customer_id', 'order_date']]
    model_df[feature_names] = model_df[feature_names].replace([np.inf, -np.inf], np.nan).astype('float32')

    return model_df
