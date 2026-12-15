import numpy as np
import pandas as pd


FEATURE_NAMES = [
    'n_items', 'share_accessories', 'share_food', 'share_footwear',
    'share_home', 'share_perfume_beauty', 'share_toys',
    'min_loyalty', 'max_loyalty', 'avg_discount',
    'median_price', 'min_price', 'max_item_price', 'std_price',
    'n_categories', 'n_subcategories', 'share_dresses', 'share_socks_tights',
    'share_underwear', 'share_jeans', 'share_tee_shirts_polos', 'share_sport_shoes',
    'share_brand_4432', 'share_brand_3246', 'customer_past_buy_rate',
    'customer_full_buyout_share_all', 'customer_partial_buyout_share_all', 'customer_zero_buyout_share_all',
    'customer_full_buyout_share_14d', 'customer_zero_buyout_share_14d',
    'customer_full_buyout_share_30d', 'customer_partial_buyout_share_30d', 'customer_zero_buyout_share_30d',
    'customer_full_buyout_share_90d',
    'customer_item_buy_rate_all', 'customer_item_buy_rate_14d', 'customer_item_buy_rate_30d',
    'customer_item_buy_rate_90d', 'customer_item_buy_rate_365d',
    'customer_avg_price_all', 'avg_price_diff_all', 'customer_avg_price_90d', 'avg_price_diff_90d',
    'total_price', 'n_unique_products', 'price_range', 'price_cv',
    'share_gender_kids', 'share_gender_men_unisex', 'share_gender_women',
    'customer_known_orders', 'customer_items_before', 'customer_total_price_before',
    'customer_no_buy_history', 'customer_avg_item_price', 'customer_avg_item_discount',
    'relative_n_items', 'relative_avg_price', 'discount_difference_weighted',
    'top_price_gap_share', 'repeat_item_share', 'most_frequent_product_share',
    'customer_buy_rate_for_basket_mix', 'customer_value_buy_rate_all', 'value_vs_item_buy_rate',
    'relative_order_value', 'min_brand_freq', 'customer_zero_buyout_share_365d', 'min_category2_freq'
]

def build_order_table(orders):
    """Переход от товарных позиций к отдельным заказам."""
    return orders.groupby('order_id', as_index=False).agg(
        customer_id=('customer_id', 'first'),
        order_date=('order_date', 'first'),
        n_items=('product_id', 'size')
    )


def build_target(orders):
    """Доля выкупленных товарных позиций в заказе."""
    return orders.groupby('order_id')['shipped'].mean()


def build_basket_features(orders, products, order_df):
    """Основные характеристики текущей корзины."""

    basket_items = orders[['order_id', 'product_id']].merge(
        products[['product_id', 'category', 'category2', 'brand']],
        on='product_id', how='left', validate='many_to_one'
    )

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
        max_item_price=('product_price', 'max')
    )

    price_by_order['std_price'] = by_order['product_price'].std(ddof=0)

    for name in price_by_order.columns:
        model_df[name] = model_df['order_id'].map(price_by_order[name])

    # Количество категорий и подкатегорий
    diversity_by_order = basket_items.groupby('order_id').agg(
        n_categories=('category', 'nunique'),
        n_subcategories=('category2', 'nunique')
    )

    for name in diversity_by_order.columns:
        model_df[name] = model_df['order_id'].map(diversity_by_order[name])

    # Доли отдельных подкатегорий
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

    # Доли отдельных брендов, выбранных при отборе признаков
    selected_brands = ['brand_4432', 'brand_3246']

    for brand in selected_brands:
        is_brand = basket_items['brand'].eq(brand).fillna(False)
        share_by_order = is_brand.groupby(basket_items['order_id']).mean()
        model_df[f'share_{brand}'] = model_df['order_id'].map(share_by_order)

    return model_df


def history_dates(model_df, calendar_days=False):
    """Определяем последнюю доступную дату истории заказа."""

    dates = model_df[['order_id', 'customer_id', 'order_date']].copy()

    if calendar_days:
        dates['order_date'] = dates['order_date'].dt.normalize()

    # Предполагаем, что результат выкупа известен через 14 дней
    dates['cutoff'] = dates['order_date'] - pd.Timedelta(days=14)

    return dates


def cumulative_stats(data, **aggregations):
    """Накопленные статистики каждого клиента по датам."""

    daily = data.groupby(['customer_id', 'order_date'], as_index=False).agg(**aggregations)
    daily = daily.sort_values(['customer_id', 'order_date'])

    columns = list(aggregations)
    daily[columns] = daily.groupby('customer_id')[columns].cumsum()

    return daily.sort_values('order_date')


def totals_at(dates, daily, days_back=0, fill_zero=True):
    """Получаем накопленные статистики клиента на дату cutoff минус days_back включительно."""

    lookup = dates[['order_id', 'customer_id', 'cutoff']].copy()
    lookup['cutoff'] -= pd.Timedelta(days=days_back)

    matched = pd.merge_asof(
        lookup.sort_values('cutoff'), daily,
        left_on='cutoff', right_on='order_date',
        by='customer_id', direction='backward'
    )

    result = matched.set_index('order_id').drop(columns=['customer_id', 'cutoff', 'order_date'])

    if fill_zero:
        result = result.fillna(0)

    return result


def divide(numerator, denominator):
    """Деление с сохранением NaN при отсутствии истории."""
    return numerator / denominator.where(denominator > 0)


def build_customer_features(orders, model_df):
    """Исторические характеристики выкупа клиента."""

    dates = history_dates(model_df)

    # Используем только заказы с известными исходами всех позиций
    target_stats = orders.groupby('order_id')['shipped'].agg(['mean', 'count', 'size'])
    target = target_stats.loc[target_stats['count'] == target_stats['size'], 'mean']

    past = model_df[['order_id', 'customer_id', 'order_date']].copy()
    past['buy_rate'] = past['order_id'].map(target)
    past = past.dropna(subset=['buy_rate'])

    # Разделяем заказы по типу выкупа
    past['full'] = past['buy_rate'] == 1
    past['partial'] = past['buy_rate'].between(0, 1, inclusive='neither')
    past['zero'] = past['buy_rate'] == 0

    # Накопленные статистики по заказам
    daily = cumulative_stats(
        past,
        n_orders=('buy_rate', 'size'),
        buy_rate_sum=('buy_rate', 'sum'),
        full=('full', 'sum'),
        partial=('partial', 'sum'),
        zero=('zero', 'sum')
    )

    all_history = totals_at(dates, daily)
    result = pd.DataFrame(index=all_history.index)

    # Средняя доля выкупа по всем прошлым заказам
    result['customer_past_buy_rate'] = divide(all_history['buy_rate_sum'], all_history['n_orders'])

    # Доли полного, частичного и нулевого выкупа
    for period in ['all', 14, 30, 90, 365]:
        if period == 'all':
            counts = all_history
            suffix = 'all'
        else:
            counts = all_history - totals_at(dates, daily, period)
            suffix = f'{period}d'

        for kind in ['full', 'partial', 'zero']:
            name = f'customer_{kind}_buyout_share_{suffix}'

            if name in FEATURE_NAMES:
                result[name] = divide(counts[kind], counts['n_orders'])

    # Исторический выкуп по товарным позициям
    known_items = orders[orders['order_id'].isin(target.index)]

    daily = cumulative_stats(known_items, n_items=('shipped', 'size'), n_bought=('shipped', 'sum'))
    all_history = totals_at(dates, daily)

    for period in ['all', 14, 30, 90, 365]:
        if period == 'all':
            counts = all_history
            suffix = 'all'
        else:
            counts = all_history - totals_at(dates, daily, period)
            suffix = f'{period}d'

        result[f'customer_item_buy_rate_{suffix}'] = divide(counts['n_bought'], counts['n_items'])

    return model_df.join(result.astype('float32'), on='order_id', validate='one_to_one')


def build_extra_features(orders, products, model_df):
    """Дополнительные признаки корзины и истории клиента."""

    current = model_df.set_index('order_id')
    extra = pd.DataFrame(index=current.index)

    items = orders.merge(
        products[['product_id', 'brand', 'category', 'category2', 'gender_product']],
        on='product_id', how='left', validate='many_to_one'
    )

    by_order = items.groupby('order_id')

    # Стоимость и разнообразие текущей корзины
    extra['total_price'] = by_order['product_price'].sum().astype('float32')
    extra['n_unique_products'] = by_order['product_id'].nunique().astype('float32')
    extra['price_range'] = current['max_item_price'] - current['min_price']
    extra['price_cv'] = divide(by_order['product_price'].std(ddof=1), current['avg_price'])

    # Доля повторяющихся товарных позиций
    extra['repeat_item_share'] = (current['n_items'] - extra['n_unique_products']) / current['n_items']

    # Доля наиболее часто встречающегося товара
    product_counts = orders.groupby(['order_id', 'product_id']).size()
    most_frequent_count = product_counts.groupby('order_id').max()
    extra['most_frequent_product_share'] = most_frequent_count / current['n_items']

    # Разница между двумя самыми дорогими позициями
    sorted_prices = orders[['order_id', 'product_price']].sort_values(['order_id', 'product_price'], ascending=[True, False])
    price_rank = sorted_prices.groupby('order_id').cumcount()
    second_price = sorted_prices.loc[price_rank == 1].set_index('order_id')['product_price']

    extra['top_price_gap_share'] = divide(current['max_item_price'] - second_price.reindex(extra.index), current['max_item_price'])

    # Доли товаров для женщин, мужчин и детей
    gender = pd.crosstab(items['order_id'], items['gender_product'], normalize='index')

    gender_features = {
        'WOMEN': 'share_gender_women',
        'MEN+UNISEX': 'share_gender_men_unisex',
        'KIDS': 'share_gender_kids'
    }

    for group, name in gender_features.items():
        if group in gender.columns:
            extra[name] = gender[group]
        else:
            extra[name] = 0.0

    print('дополнительные признаки корзины')

    # Историческая популярность брендов и подкатегорий
    # Используем только позиции, заказанные до текущего дня
    items['order_day'] = items['order_date'].dt.normalize()
    items_per_day = items.groupby('order_day').size().sort_index()
    total_before = items_per_day.cumsum() - items_per_day

    for col in ['brand', 'category2']:
        daily = items.groupby([col, 'order_day'], observed=True).size().reset_index(name='count').sort_values([col, 'order_day'])

        before = daily.groupby(col, observed=True)['count'].cumsum() - daily['count']
        daily['frequency'] = divide(before, daily['order_day'].map(total_before)).fillna(0)

        frequency = items[['order_id', 'order_day', col]].merge(
            daily[[col, 'order_day', 'frequency']],
            on=[col, 'order_day'], how='left', validate='many_to_one'
        )

        extra[f'min_{col}_freq'] = frequency.groupby('order_id')['frequency'].min()

    print('популярность брендов и подкатегорий')

    # Исторические средние по заказам клиента
    dates = history_dates(model_df)

    daily = cumulative_stats(
        model_df,
        price_sum=('avg_price', 'sum'),
        price_count=('avg_price', 'count'),
        n_items=('n_items', 'sum'),
        n_orders=('n_items', 'count')
    )

    all_history = totals_at(dates, daily)
    recent_history = all_history - totals_at(dates, daily, 90)

    # Привычная средняя цена за всю историю и за 90 дней
    for period, counts in [('all', all_history), ('90d', recent_history)]:
        mean_price = divide(counts['price_sum'], counts['price_count'])
        extra[f'customer_avg_price_{period}'] = mean_price.astype('float32')
        extra[f'avg_price_diff_{period}'] = current['avg_price'] - mean_price

    # Размер текущей корзины относительно привычного
    usual_size = divide(all_history['n_items'], all_history['n_orders']).astype('float32')
    extra['relative_n_items'] = divide(current['n_items'], usual_size)

    # История клиента по календарным дням
    # Здесь средние рассчитываются по товарным позициям,
    # а не по отдельным заказам
    daily_orders = model_df[['order_id', 'customer_id', 'order_date', 'n_items', 'avg_discount']].copy()
    daily_orders['order_date'] = daily_orders['order_date'].dt.normalize()
    daily_orders['total_price'] = daily_orders['order_id'].map(extra['total_price'])
    daily_orders['discount_sum'] = daily_orders['avg_discount'] * daily_orders['n_items']

    daily = cumulative_stats(
        daily_orders,
        n_orders=('n_items', 'size'),
        n_items=('n_items', 'sum'),
        price_sum=('total_price', 'sum'),
        discount_sum=('discount_sum', 'sum')
    )

    known = totals_at(history_dates(model_df, calendar_days=True), daily, fill_zero=False)

    # Объем доступной истории клиента
    extra['customer_known_orders'] = known['n_orders'].fillna(0).astype('float32')
    extra['customer_items_before'] = known['n_items'].fillna(0)
    extra['customer_total_price_before'] = known['price_sum'].fillna(0).astype('float32')
    extra['customer_no_buy_history'] = extra['customer_known_orders'] == 0

    # Средняя историческая цена и скидка товарной позиции
    usual_price = divide(known['price_sum'], known['n_items'])
    usual_discount = divide(known['discount_sum'], known['n_items'])

    extra['customer_avg_item_price'] = usual_price
    extra['customer_avg_item_discount'] = usual_discount

    # Сравнение текущего заказа с привычками клиента
    extra['relative_avg_price'] = divide(current['avg_price'], usual_price)
    extra['discount_difference_weighted'] = current['avg_discount'] - usual_discount

    usual_order_value = divide(extra['customer_total_price_before'], extra['customer_known_orders'])
    extra['relative_order_value'] = divide(extra['total_price'], usual_order_value)

    print('история цен и привычек клиента')

    # Для признаков выкупа берем только заказы
    # с известными результатами всех товарных позиций
    complete = orders.groupby('order_id')['shipped'].agg(['count', 'size'])
    known_ids = complete.index[complete['count'] == complete['size']]
    known_items = items[items['order_id'].isin(known_ids)]

    # Персональный выкуп с учетом состава текущей корзины
    overall = current['customer_item_buy_rate_all']
    mix = overall.copy()

    categories = ['CLOTHES', 'FOOTWEAR', 'ACCESSORIES', 'PERFUME & BEAUTY', 'HOME', 'TOYS', 'FOOD']

    for category in categories:
        category_items = known_items[known_items['category'] == category]

        daily = cumulative_stats(category_items, n_items=('shipped', 'size'), n_bought=('shipped', 'sum'))
        counts = totals_at(dates, daily)

        rate = divide(counts['n_bought'], counts['n_items']).astype('float32')
        name = category.lower().replace(' & ', '_')

        # Если истории по категории нет, используется
        # общая историческая доля выкупа клиента
        difference = (rate - overall).fillna(0)
        mix = mix + current[f'share_{name}'] * difference

    extra['customer_buy_rate_for_basket_mix'] = mix

    print('выкуп с учетом состава корзины')

    # Историческая доля выкупа по стоимости товаров
    value_items = known_items[['customer_id', 'order_date', 'product_price', 'shipped']].copy()
    value_items['bought_value'] = value_items['product_price'] * value_items['shipped']

    daily = cumulative_stats(value_items, ordered_value=('product_price', 'sum'), bought_value=('bought_value', 'sum'))
    known = totals_at(dates, daily, fill_zero=False)

    rate = divide(known['bought_value'], known['ordered_value'])
    extra['customer_value_buy_rate_all'] = rate

    # Разница между выкупом по стоимости и количеству
    extra['value_vs_item_buy_rate'] = rate - overall

    print('выкуп по стоимости')

    return model_df.join(extra, on='order_id', validate='one_to_one')


def build_features(orders, products):
    """Формируем итоговую таблицу из 69 признаков."""

    orders = orders.copy()

    # Сохраняем типы данных из исходных экспериментов
    orders['order_date'] = pd.to_datetime(orders['order_date']).astype('datetime64[ns]')

    for col in ['shipped', 'product_price', 'loyalty_percent', 'discount_percent']:
        orders[col] = pd.to_numeric(orders[col], errors='raise').astype('float32')

    # Формируем таблицу заказов
    order_df = build_order_table(orders)

    # Основные признаки текущей корзины
    model_df = build_basket_features(orders, products, order_df)

    print('основные признаки корзины')

    # Приведение промежуточных признаков к float32,
    # как в оригинальном ноутбуке
    metadata = ['order_id', 'customer_id', 'order_date', 'n_items']
    basket_features = [col for col in model_df.columns if col not in metadata]
    model_df[basket_features] = model_df[basket_features].astype('float32')

    # Исторические признаки выкупа
    model_df = build_customer_features(orders, model_df)

    print('история выкупа клиента')

    # Дополнительные признаки
    model_df = build_extra_features(orders, products, model_df)

    # Оставляем только признаки финальной модели
    model_df = model_df[['order_id', 'customer_id', 'order_date'] + FEATURE_NAMES].copy()
    model_df[FEATURE_NAMES] = model_df[FEATURE_NAMES].replace([np.inf, -np.inf], np.nan).astype('float32')

    print(f'все признаки готовы: {len(FEATURE_NAMES)}')
    print(f'количество заказов: {len(model_df)}')

    return model_df