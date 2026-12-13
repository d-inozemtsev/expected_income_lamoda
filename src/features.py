import numpy as np
import pandas as pd


FEATURE_NAMES = [
    'n_items', 'share_accessories', 'share_clothes', 'share_food',
    'share_footwear', 'share_home', 'share_perfume_beauty', 'share_toys',
    'avg_loyalty', 'median_loyalty', 'min_loyalty', 'max_loyalty',
    'avg_discount', 'avg_price', 'median_price', 'min_price', 'max_item_price',
    'std_price', 'max_price_share', 'n_categories', 'n_subcategories',
    'share_dresses', 'share_socks_tights', 'share_underwear', 'share_jeans',
    'share_tee_shirts_polos', 'share_sport_shoes', 'share_brand_4432',
    'share_brand_3246', 'customer_past_buy_rate', 'customer_orders_14d',
    'customer_buy_rate_14d', 'customer_orders_30d', 'customer_buy_rate_30d',
    'customer_orders_90d', 'customer_buy_rate_90d', 'customer_orders_365d',
    'customer_buy_rate_365d', 'customer_full_buyout_share_all',
    'customer_partial_buyout_share_all', 'customer_zero_buyout_share_all',
    'customer_full_buyout_share_14d', 'customer_partial_buyout_share_14d',
    'customer_zero_buyout_share_14d', 'customer_full_buyout_share_30d',
    'customer_partial_buyout_share_30d', 'customer_zero_buyout_share_30d',
    'customer_full_buyout_share_90d', 'customer_item_buy_rate_all',
    'customer_item_buy_rate_14d', 'customer_item_buy_rate_30d',
    'customer_item_buy_rate_90d', 'customer_item_buy_rate_365d',
    'total_price', 'repeat_item_share', 'customer_buy_rate_for_basket_mix',
    'share_gender_women', 'min_brand_freq', 'relative_avg_price',
    'relative_order_value', 'customer_zero_buyout_share_365d', 'min_category2_freq'
]


def build_order_table(orders):
    return orders.groupby('order_id', as_index=False).agg(
        customer_id=('customer_id', 'first'),
        order_date=('order_date', 'first'),
        n_items=('product_id', 'size')
    )


def build_target(orders):
    return orders.groupby('order_id')['shipped'].mean()


def build_basket_features(orders, products, order_df):
    basket_items = orders[['order_id', 'product_id']].merge(products[['product_id', 'category', 'category2', 'brand']], on='product_id', how='left', validate='many_to_one')

    # Доли товаров каждой категории
    category_shares = pd.crosstab(basket_items['order_id'], basket_items['category'].fillna('UNKNOWN'), normalize='index')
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

    # Количество категорий и подкатегорий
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

    matched = pd.merge_asof(dates.sort_values('cutoff'), daily.sort_values('order_date'), left_on='cutoff', right_on='order_date', by='customer_id', direction='backward')

    return matched.set_index('order_id')[columns].fillna(0)


def build_customer_features(orders, model_df):
    window_days = [14, 30, 90, 365]

    # Заказы с известными результатами выкупа
    target_stats = orders.groupby('order_id')['shipped'].agg(['mean', 'count', 'size'])
    known_target = target_stats.loc[target_stats['count'] == target_stats['size'], 'mean']

    order_df = model_df[['order_id', 'customer_id', 'order_date']].copy()
    order_df['buy_rate'] = order_df['order_id'].map(known_target)
    past_orders = order_df.dropna(subset=['buy_rate']).copy()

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

    for period in ['all', 14, 30, 90, 365]:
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
            if period == 365 and kind != 'zero':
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


def build_extra_features(orders, products, model_df):
    orders_by_id = model_df.set_index('order_id')

    item_details = orders[['order_id', 'customer_id', 'order_date', 'product_id', 'product_price', 'shipped']].merge(products[['product_id', 'brand', 'category', 'category2', 'gender_product']], on='product_id', how='left', validate='many_to_one')

    by_order = item_details.groupby('order_id')
    extra = pd.DataFrame(index=orders_by_id.index)

    # Дополнительные признаки корзины
    extra['total_price'] = by_order['product_price'].sum().astype('float32')
    extra['repeat_item_share'] = (orders_by_id['n_items'] - by_order['product_id'].nunique().astype('float32')) / orders_by_id['n_items']

    gender_shares = pd.crosstab(item_details['order_id'], item_details['gender_product'], normalize='index')

    if 'WOMEN' in gender_shares.columns:
        extra['share_gender_women'] = gender_shares['WOMEN']
    else:
        extra['share_gender_women'] = 0.0

    print('дополнительные признаки корзины')

    # Историческая популярность брендов и подкатегорий
    item_details['order_day'] = item_details['order_date'].dt.normalize()
    items_per_day = item_details.groupby('order_day').size().sort_index()
    items_before_day = items_per_day.cumsum() - items_per_day

    for col in ['brand', 'category2']:
        daily_counts = item_details.groupby([col, 'order_day'], observed=True).size().reset_index(name='count_today').sort_values([col, 'order_day'])

        count_before_day = daily_counts.groupby(col, observed=True)['count_today'].cumsum() - daily_counts['count_today']
        total_before_day = daily_counts['order_day'].map(items_before_day)

        daily_counts['frequency'] = (count_before_day / total_before_day.where(total_before_day > 0)).fillna(0)

        item_frequency = item_details[['order_id', 'order_day', col]].merge(daily_counts[[col, 'order_day', 'frequency']], on=[col, 'order_day'], how='left', validate='many_to_one')

        extra[f'min_{col}_freq'] = item_frequency.groupby('order_id')['frequency'].min()

    print('популярность брендов и подкатегорий')

    # Сравнение цен с историей клиента
    history_orders = orders_by_id[['customer_id', 'order_date', 'n_items']].copy()
    history_orders['order_date'] = history_orders['order_date'].dt.normalize().astype('datetime64[ns]')
    history_orders['order_price'] = extra['total_price']

    daily = history_orders.groupby(['customer_id', 'order_date'], as_index=False).agg(
        n_orders=('n_items', 'size'),
        n_items=('n_items', 'sum'),
        price_sum=('order_price', 'sum')
    ).sort_values(['customer_id', 'order_date'])

    columns = ['n_orders', 'n_items', 'price_sum']
    daily[columns] = daily.groupby('customer_id')[columns].cumsum()

    history_dates = history_orders.reset_index()[['order_id', 'customer_id', 'order_date']]
    history_dates['cutoff'] = history_dates['order_date'] - pd.Timedelta(days=14)

    known = totals_at(history_dates, daily, columns)

    usual_price = (known['price_sum'] / known['n_items'].where(known['n_items'] > 0)).astype('float32')
    usual_order_value = known['price_sum'].astype('float32') / known['n_orders'].astype('float32').where(known['n_orders'] > 0)

    extra['relative_avg_price'] = orders_by_id['avg_price'] / usual_price.where(usual_price > 0)
    extra['relative_order_value'] = extra['total_price'] / usual_order_value.where(usual_order_value > 0)

    print('история цен клиента')

    # Выкуп клиента с учетом состава корзины
    history_dates = model_df[['order_id', 'customer_id', 'order_date']].copy()
    history_dates['cutoff'] = (history_dates['order_date'] - pd.Timedelta(days=14)).astype('datetime64[ns]')

    known_items = item_details[item_details['shipped'].notna()]
    overall_buy_rate = orders_by_id['customer_item_buy_rate_all']
    mix_buy_rate = overall_buy_rate.copy()

    categories = ['CLOTHES', 'FOOTWEAR', 'ACCESSORIES', 'PERFUME & BEAUTY', 'HOME', 'TOYS', 'FOOD']

    for category in categories:
        items = known_items[known_items['category'] == category]

        daily = items.groupby(['customer_id', 'order_date'], as_index=False).agg(
            n_items=('shipped', 'size'),
            n_bought=('shipped', 'sum')
        )

        daily['order_date'] = daily['order_date'].astype('datetime64[ns]')
        daily = daily.sort_values(['customer_id', 'order_date'])

        columns = ['n_items', 'n_bought']
        daily[columns] = daily.groupby('customer_id')[columns].cumsum()

        counts = totals_at(history_dates, daily, columns)
        category_buy_rate = (counts['n_bought'] / counts['n_items'].where(counts['n_items'] > 0)).astype('float32')

        name = category.lower().replace(' & ', '_')
        mix_buy_rate = mix_buy_rate + orders_by_id[f'share_{name}'] * (category_buy_rate - overall_buy_rate).fillna(0)

    extra['customer_buy_rate_for_basket_mix'] = mix_buy_rate

    print('выкуп с учетом состава корзины')

    return model_df.join(extra, on='order_id', validate='one_to_one')


def build_features(orders, products):
    order_df = build_order_table(orders)

    model_df = build_basket_features(orders, products, order_df)
    print('признаки корзины')

    model_df = build_customer_features(orders, model_df)
    print('история клиента')

    history_features = [col for col in model_df.columns if col not in ['order_id', 'customer_id', 'order_date', 'n_items']]
    model_df[history_features] = model_df[history_features].astype('float32')

    model_df = build_extra_features(orders, products, model_df)

    model_df = model_df[['order_id', 'customer_id', 'order_date'] + FEATURE_NAMES]
    model_df[FEATURE_NAMES] = model_df[FEATURE_NAMES].replace([np.inf, -np.inf], np.nan).astype('float32')

    print('все признаки готовы')

    return model_df