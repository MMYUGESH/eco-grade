import pandas as pd
import json

def check_columns():
    # We load a sample of the raw dataset to check column availability for France
    print("Loading raw dataset chunks...")
    cols_to_check = [
        'countries', 'ingredients_text', 'environmental_score_grade',
        'carbon-footprint_100g', 'nutriscore_grade', 'additives', 'additives_n',
        'energy-kcal_100g', 'fat_100g', 'saturated-fat_100g', 'carbohydrates_100g',
        'sugars_100g', 'fiber_100g', 'proteins_100g', 'salt_100g'
    ]
    
    # Read first 500k rows
    df = pd.read_csv('en.openfoodfacts.org.products.csv', sep='\t', low_memory=False, nrows=500000, usecols=lambda c: c in cols_to_check)
    
    df['countries'] = df['countries'].astype(str).str.lower()
    df_france = df[df['countries'].str.contains('france', na=False)]
    
    print(f"Rows from France: {len(df_france)}")
    print("\nNon-null counts for proposed auxiliary columns:")
    for col in cols_to_check:
        if col not in ['countries', 'ingredients_text', 'environmental_score_grade']:
            non_null = df_france[col].notna().sum()
            print(f"- {col}: {non_null} / {len(df_france)} ({non_null/len(df_france)*100:.1f}%)")

if __name__ == "__main__":
    check_columns()
