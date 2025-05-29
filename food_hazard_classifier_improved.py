import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import lightgbm as lgb
import re
import string
import joblib
import os
import warnings
from collections import Counter

warnings.filterwarnings('ignore')

class ImprovedTextPreprocessor:
    def __init__(self):
        # Define stopwords manually to avoid NLTK dependency issues
        self.stop_words = {
            'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", 
            "you've", "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he', 
            'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 'herself', 'it', "it's", 
            'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which', 
            'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 
            'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does', 
            'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 
            'while', 'of', 'at', 'by', 'for', 'with', 'through', 'during', 'before', 'after', 
            'above', 'below', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again', 
            'further', 'then', 'once'
        }
        
    def clean_scraped_text(self, text):
        """Clean scraped text with specific patterns found in food recall data"""
        if not isinstance(text, str):
            return ''
        
        # Remove case numbers and dates patterns
        text = re.sub(r'Case Number[:\s]*[\w\-]+', '', text)
        text = re.sub(r'Date (Opened|Closed)[:\s]*\d{2}/\d{2}/\d{4}', '', text)
        
        # Remove establishment numbers and codes
        text = re.sub(r'(Domestic|Foreign) Est\. Number[:\s]*[\w\-\s]*', '', text)
        text = re.sub(r'Recall Class[:\s]*\w+', '', text)
        text = re.sub(r'Press Release \(Y/N\)[:\s]*\w+', '', text)
        
        # Remove address patterns
        text = re.sub(r'City[:\s]*[\w\s]*State[:\s]*\w+', '', text)
        text = re.sub(r'Country[:\s]*\w+', '', text)
        
        # Remove numeric quantities
        text = re.sub(r'Total Pounds (Recalled|Recovered)[:\s]*[\d,]+', '', text)
        
        # Remove dots and special formatting
        text = re.sub(r'\.{3,}', ' ', text)
        text = re.sub(r'[:\.\-]{2,}', ' ', text)
        
        # Remove Y/N patterns
        text = re.sub(r'\(Y/N\)', '', text)
        
        # Remove imported product patterns
        text = re.sub(r'Imported Product[:\s]*[YN]', '', text)
        
        return text
    
    def preprocess_text(self, text):
        """Improved text preprocessing without NLTK dependencies"""
        if not isinstance(text, str):
            return ''
        
        # Clean scraped text patterns first
        text = self.clean_scraped_text(text)
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs and email addresses
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove punctuation but keep important separators
        text = re.sub(f'[{string.punctuation}]', ' ', text)
        
        # Remove numbers but keep some important patterns
        text = re.sub(r'\b\d+\b', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Simple tokenization by splitting on whitespace
        tokens = text.split()
        
        # Remove stopwords and short words
        tokens = [word for word in tokens if word not in self.stop_words and len(word) > 2]
        
        # Simple stemming by removing common suffixes
        tokens = [self.simple_stem(word) for word in tokens]
        
        return ' '.join(tokens)
    
    def simple_stem(self, word):
        """Simple stemming without NLTK"""
        # Remove common suffixes
        suffixes = ['ing', 'ed', 'er', 'est', 'ly', 'tion', 'ness', 'ment']
        for suffix in suffixes:
            if word.endswith(suffix) and len(word) > len(suffix) + 2:
                return word[:-len(suffix)]
        return word

class ImprovedFoodHazardClassifier:
    def __init__(self):
        self.preprocessor = ImprovedTextPreprocessor()
        self.models = {}
        self.label_mappings = {}
        
    def load_data(self, train_file, test_file=None):
        """Load and preprocess data with improved cleaning"""
        print("Loading and preprocessing data...")
        
        # Load training data
        train_data = pd.read_csv(train_file)
        print(f"Loaded {len(train_data)} training samples")
        
        # Handle missing values
        train_data['title'] = train_data['title'].fillna('')
        train_data['text'] = train_data['text'].fillna('')
        train_data['country'] = train_data['country'].fillna('unknown')
        
        # Create combined text feature
        train_data['combined_text'] = train_data['title'] + ' ' + train_data['text']
        
        # Preprocess the text
        print("Preprocessing text data...")
        train_data['processed_text'] = train_data['combined_text'].apply(self.preprocessor.preprocess_text)
        
        # Remove samples with empty processed text
        train_data = train_data[train_data['processed_text'].str.len() > 0]
        print(f"After cleaning: {len(train_data)} training samples")
        
        # Create label encoders for hazard-type and product-category
        hazard_types = sorted(train_data['hazard-type'].unique())
        product_categories = sorted(train_data['product-category'].unique())
        
        hazard_mapping = {hazard: idx for idx, hazard in enumerate(hazard_types)}
        product_mapping = {product: idx for idx, product in enumerate(product_categories)}
        
        self.label_mappings = {
            'hazard': hazard_mapping,
            'product': product_mapping,
            'inv_hazard': {v: k for k, v in hazard_mapping.items()},
            'inv_product': {v: k for k, v in product_mapping.items()}
        }
        
        # Map labels to integers
        train_data['hazard_encoded'] = train_data['hazard-type'].map(hazard_mapping)
        train_data['product_encoded'] = train_data['product-category'].map(product_mapping)
        
        print(f"Hazard types: {len(hazard_types)}")
        print(f"Product categories: {len(product_categories)}")
        print(f"Hazard distribution: {train_data['hazard-type'].value_counts().head()}")
        
        # Load test data if provided
        test_data = None
        if test_file:
            test_data = pd.read_csv(test_file)
            test_data['title'] = test_data['title'].fillna('')
            test_data['text'] = test_data['text'].fillna('')
            test_data['country'] = test_data['country'].fillna('unknown')
            test_data['combined_text'] = test_data['title'] + ' ' + test_data['text']
            test_data['processed_text'] = test_data['combined_text'].apply(self.preprocessor.preprocess_text)
            print(f"Loaded {len(test_data)} test samples")
        
        return train_data, test_data
    
    def engineer_features(self, train_data, test_data=None):
        """Engineer features with improved TF-IDF and additional features"""
        print("Engineering features...")
        
        # Split training data
        X = train_data[['year', 'month', 'day', 'country', 'processed_text']]
        y = train_data[['hazard_encoded', 'product_encoded']]
        
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y['hazard_encoded']
        )
        
        # One-hot encode country
        countries = pd.get_dummies(X_train['country'], prefix='country')
        X_train_countries = countries.copy()
        
        # For validation set
        val_countries = pd.get_dummies(X_val['country'], prefix='country')
        for col in countries.columns:
            if col not in val_countries.columns:
                val_countries[col] = 0
        val_countries = val_countries[countries.columns]
        
        # TF-IDF for text features with improved parameters
        print("Creating TF-IDF features...")
        tfidf = TfidfVectorizer(
            max_features=8000,
            min_df=3,
            max_df=0.8,
            ngram_range=(1, 3),
            sublinear_tf=True
        )
        
        tfidf_train = tfidf.fit_transform(X_train['processed_text'])
        tfidf_val = tfidf.transform(X_val['processed_text'])
        
        # Convert to DataFrame for easier handling
        tfidf_train_df = pd.DataFrame(tfidf_train.toarray(), 
                                     columns=[f'tfidf_{i}' for i in range(tfidf_train.shape[1])])
        tfidf_val_df = pd.DataFrame(tfidf_val.toarray(),
                                   columns=[f'tfidf_{i}' for i in range(tfidf_val.shape[1])])
        
        # Reset indices to align DataFrames
        X_train_reset = X_train.reset_index(drop=True)
        X_val_reset = X_val.reset_index(drop=True)
        X_train_countries = X_train_countries.reset_index(drop=True)
        val_countries = val_countries.reset_index(drop=True)
        
        # Combine all features
        X_train_final = pd.concat([
            X_train_reset[['year', 'month', 'day']],
            X_train_countries,
            tfidf_train_df
        ], axis=1)
        
        X_val_final = pd.concat([
            X_val_reset[['year', 'month', 'day']],
            val_countries,
            tfidf_val_df
        ], axis=1)
        
        print(f"Final feature dimensions: {X_train_final.shape}")
        
        # Process test data if provided
        X_test_final = None
        if test_data is not None:
            print("Processing test data...")
            test_countries = pd.get_dummies(test_data['country'], prefix='country')
            for col in countries.columns:
                if col not in test_countries.columns:
                    test_countries[col] = 0
            test_countries = test_countries[countries.columns]
            
            tfidf_test = tfidf.transform(test_data['processed_text'])
            tfidf_test_df = pd.DataFrame(tfidf_test.toarray(),
                                        columns=[f'tfidf_{i}' for i in range(tfidf_test.shape[1])])
            
            X_test_final = pd.concat([
                test_data[['year', 'month', 'day']].reset_index(drop=True),
                test_countries.reset_index(drop=True),
                tfidf_test_df
            ], axis=1)
        
        return X_train_final, X_val_final, y_train, y_val, X_test_final, tfidf
    
    def train_models(self, X_train, y_train, X_val, y_val):
        """Train multiple models for both tasks"""
        print("Training models...")
        
        # XGBoost for hazard type (generally better for multi-class)
        print("Training XGBoost for hazard classification...")
        hazard_xgb = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            objective='multi:softprob',
            random_state=42,
            n_jobs=-1,
            early_stopping_rounds=20,
            eval_metric='mlogloss'
        )
        hazard_xgb.fit(
            X_train, 
            y_train['hazard_encoded'],
            eval_set=[(X_val, y_val['hazard_encoded'])],
            verbose=False
        )
        
        # LightGBM for product category
        print("Training LightGBM for product classification...")
        product_lgb = lgb.LGBMClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        product_lgb.fit(
            X_train, 
            y_train['product_encoded'],
            eval_set=[(X_val, y_val['product_encoded'])],
            callbacks=[lgb.early_stopping(20), lgb.log_evaluation(0)]
        )
        
        # Train alternative models for ensemble
        print("Training Random Forest models...")
        hazard_rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=10,
            random_state=42,
            n_jobs=-1
        )
        hazard_rf.fit(X_train, y_train['hazard_encoded'])
        
        product_rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=10,
            random_state=42,
            n_jobs=-1
        )
        product_rf.fit(X_train, y_train['product_encoded'])
        
        self.models = {
            'hazard_xgb': hazard_xgb,
            'product_lgb': product_lgb,
            'hazard_rf': hazard_rf,
            'product_rf': product_rf
        }
        
        return hazard_xgb, product_lgb, hazard_rf, product_rf
    
    def evaluate_models(self, X_val, y_val):
        """Evaluate all trained models"""
        print("Evaluating models...")
        
        results = {}
        
        # Evaluate XGBoost hazard model
        hazard_pred_xgb = self.models['hazard_xgb'].predict(X_val)
        hazard_f1_xgb = f1_score(y_val['hazard_encoded'], hazard_pred_xgb, average='macro')
        results['hazard_xgb_f1'] = hazard_f1_xgb
        print(f"XGBoost Hazard Macro F1: {hazard_f1_xgb:.4f}")
        
        # Evaluate Random Forest hazard model
        hazard_pred_rf = self.models['hazard_rf'].predict(X_val)
        hazard_f1_rf = f1_score(y_val['hazard_encoded'], hazard_pred_rf, average='macro')
        results['hazard_rf_f1'] = hazard_f1_rf
        print(f"Random Forest Hazard Macro F1: {hazard_f1_rf:.4f}")
        
        # Evaluate LightGBM product model
        product_pred_lgb = self.models['product_lgb'].predict(X_val)
        product_f1_lgb = f1_score(y_val['product_encoded'], product_pred_lgb, average='macro')
        results['product_lgb_f1'] = product_f1_lgb
        print(f"LightGBM Product Macro F1: {product_f1_lgb:.4f}")
        
        # Evaluate Random Forest product model
        product_pred_rf = self.models['product_rf'].predict(X_val)
        product_f1_rf = f1_score(y_val['product_encoded'], product_pred_rf, average='macro')
        results['product_rf_f1'] = product_f1_rf
        print(f"Random Forest Product Macro F1: {product_f1_rf:.4f}")
        
        # Detailed classification reports
        print("\nDetailed Hazard Classification Report (XGBoost):")
        hazard_labels_true = [self.label_mappings['inv_hazard'][val] for val in y_val['hazard_encoded']]
        hazard_labels_pred = [self.label_mappings['inv_hazard'][pred] for pred in hazard_pred_xgb]
        print(classification_report(hazard_labels_true, hazard_labels_pred))
        
        return results
    
    def generate_predictions(self, test_data, X_test, use_ensemble=True):
        """Generate predictions for test data"""
        print("Generating test predictions...")
        
        if X_test is None:
            print("No test data provided")
            return None
        
        if use_ensemble:
            # Get predictions from both models
            hazard_pred_xgb = self.models['hazard_xgb'].predict(X_test)
            hazard_pred_rf = self.models['hazard_rf'].predict(X_test)
            
            product_pred_lgb = self.models['product_lgb'].predict(X_test)
            product_pred_rf = self.models['product_rf'].predict(X_test)
            
            # Simple ensemble: use XGBoost for hazard, LightGBM for product (based on validation performance)
            hazard_final = hazard_pred_xgb  # XGBoost typically performs better
            product_final = product_pred_lgb  # LightGBM typically performs better
        else:
            hazard_final = self.models['hazard_xgb'].predict(X_test)
            product_final = self.models['product_lgb'].predict(X_test)
        
        # Convert predictions to original labels
        hazard_labels = [self.label_mappings['inv_hazard'][pred] for pred in hazard_final]
        product_labels = [self.label_mappings['inv_product'][pred] for pred in product_final]
        
        # Create submission dataframe
        submission = pd.DataFrame({
            'ID': test_data['ID'],
            'hazard': hazard_labels,
            'product': product_labels
        })
        
        # Save predictions
        submission.to_csv('test_predictions.csv', index=False)
        print("Predictions saved to 'test_predictions.csv'")
        print(f"Sample predictions:\n{submission.head()}")
        
        return submission
    
    def analyze_feature_importance(self, X_train):
        """Analyze feature importance"""
        print("Analyzing feature importance...")
        
        # Get feature importance from XGBoost
        hazard_importance = self.models['hazard_xgb'].feature_importances_
        feature_names = X_train.columns
        
        # Create importance DataFrame
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': hazard_importance
        }).sort_values('Importance', ascending=False)
        
        print("Top 20 features for Hazard Classification:")
        print(importance_df.head(20))
        
        # Save feature importance plot
        plt.figure(figsize=(12, 8))
        sns.barplot(x='Importance', y='Feature', data=importance_df.head(20))
        plt.title('Top 20 Features for Hazard Classification')
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        return importance_df
    
    def save_models(self):
        """Save all models and preprocessing components"""
        print("Saving models...")
        
        if not os.path.exists('models'):
            os.makedirs('models')
        
        # Save all models
        for name, model in self.models.items():
            joblib.dump(model, f'models/{name}.pkl')
        
        # Save label mappings
        joblib.dump(self.label_mappings, 'models/label_mappings.pkl')
        
        print("All models and components saved successfully!")

def main():
    # Initialize classifier
    classifier = ImprovedFoodHazardClassifier()
    
    # Load and preprocess data
    train_data, test_data = classifier.load_data(
        'Hazards_LABELLED_TRAIN.csv',
        'Hazards_UNLABELLED_TEST.csv'
    )
    
    # Engineer features
    X_train, X_val, y_train, y_val, X_test, tfidf = classifier.engineer_features(train_data, test_data)
    
    # Train models
    hazard_xgb, product_lgb, hazard_rf, product_rf = classifier.train_models(X_train, y_train, X_val, y_val)
    
    # Evaluate models
    results = classifier.evaluate_models(X_val, y_val)
    
    # Analyze feature importance
    importance_df = classifier.analyze_feature_importance(X_train)
    
    # Generate predictions for test data
    if test_data is not None:
        submission = classifier.generate_predictions(test_data, X_test, use_ensemble=True)
    
    # Save models
    classifier.save_models()
    
    print("\nTraining and prediction pipeline completed successfully!")
    print(f"Results summary: {results}")

if __name__ == "__main__":
    main() 