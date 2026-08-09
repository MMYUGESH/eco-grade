import pandas as pd

def analyze_dataset():
    print("Loading dataset...")
    try:
        # Load the metadata which has countries and ingredients_tags
        df = pd.read_csv('eco_score_metadata.csv')
    except Exception as e:
        print(f"Error reading file: {e}")
        return

    # Filter for products originating in France
    # Countries might contain 'France', 'en:france', etc. We'll check for 'france' in string.
    df['countries'] = df['countries'].astype(str).str.lower()
    df_france = df[df['countries'].str.contains('france', na=False)]
    
    print(f"Total products in dataset: {len(df)}")
    print(f"Total products with origin 'France': {len(df_france)}")

    # Determine language based on ingredients_tags prefix
    def get_language(tags):
        if not isinstance(tags, str):
            return 'unknown'
        tags_list = tags.split(',')
        en_count = sum(1 for tag in tags_list if tag.strip().startswith('en:'))
        fr_count = sum(1 for tag in tags_list if tag.strip().startswith('fr:'))
        if en_count > fr_count and en_count > 0:
            return 'english'
        elif fr_count >= en_count and fr_count > 0:
            return 'french'
        else:
            return 'other'

    df_france['inferred_language'] = df_france['ingredients_tags'].apply(get_language)
    
    lang_counts = df_france['inferred_language'].value_counts()
    
    print("\nLanguage breakdown for France origin products:")
    for lang, count in lang_counts.items():
        print(f"- {lang}: {count}")

if __name__ == "__main__":
    analyze_dataset()
