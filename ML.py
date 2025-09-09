"""
Complete Machine Learning Anti-Money Laundering Detector (Fixed Version)
Integrates with rule-based fan-in/fan-out system for advanced pattern detection
ONLY analyzes flagged transactions, no networkx dependency, with model persistence
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import pickle
from datetime import datetime, timedelta
import os
import warnings
warnings.filterwarnings('ignore')

class MLAMLDetector:
    """
    Complete Machine Learning Anti-Money Laundering Pattern Detector
    Takes flagged accounts from rule-based system and applies ML analysis
    ONLY analyzes the specific transactions that caused flagging
    """
    
    def __init__(self, transactions_file='LI-Small_Trans.csv', flagged_file='fan_pattern_results_combined.csv'):
        print("🤖 ML-BASED ANTI-MONEY LAUNDERING DETECTOR (v2.0)")
        print("="*60)
        print("🔍 Analyzing ONLY flagged transactions with machine learning")
        print("🎯 Goal: Distinguish legitimate business vs money laundering")
        
        # Load data
        self.transactions_file = transactions_file
        self.flagged_file = flagged_file
        self.model_file = 'aml_models.pkl'
        self.scaler_file = 'aml_scaler.pkl'
        
        self.load_data()
        
        # Initialize ML models
        self.scaler = StandardScaler()
        self.business_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.anomaly_detector = IsolationForest(contamination=0.15, random_state=42)
        self.cluster_model = KMeans(n_clusters=4, random_state=42)
        
        # Check if we should load existing models
        self.models_trained = False
        if os.path.exists(self.model_file) and os.path.exists(self.scaler_file):
            choice = input("\n🤖 Found existing trained models. Use them? (y/n): ").lower().strip()
            if choice == 'y' or choice == 'yes':
                self.load_models()
        
        # Results storage
        self.ml_flagged_accounts = []
        self.feature_importance = {}
        
    def load_data(self):
        """Load transaction data and flagged accounts"""
        try:
            # Load transactions
            self.df = pd.read_csv(self.transactions_file)
            print(f"✅ Loaded {len(self.df):,} transactions")
            
            # Map columns to standard format
            column_mapping = {
                'Account': 'sender',
                'Account.1': 'receiver', 
                'Amount Received': 'amount',
                'Receiving Currency': 'currency',
                'Timestamp': 'timestamp'
            }
            
            for old_col, new_col in column_mapping.items():
                if old_col in self.df.columns:
                    self.df[new_col] = self.df[old_col]
            
            # Convert amounts to numeric
            if 'amount' in self.df.columns:
                self.df['amount'] = pd.to_numeric(self.df['amount'], errors='coerce').fillna(0)
            
            # Load flagged accounts from rule-based system
            if os.path.exists(self.flagged_file):
                self.flagged_df = pd.read_csv(self.flagged_file)
                self.flagged_accounts = set(self.flagged_df['Account'].values)
                print(f"✅ Loaded {len(self.flagged_accounts)} flagged accounts from rule-based system")
                
                # 🔥 KEY FIX: Filter to ONLY transactions that caused flagging
                original_count = len(self.df)
                self.df = self._filter_to_flagged_transactions_only()
                print(f"🎯 Filtered from {original_count:,} to {len(self.df):,} transactions that caused flagging")
                
            else:
                print("⚠️ No flagged accounts file found, using sample accounts for demo")
                all_senders = set(self.df['sender'].unique()) if 'sender' in self.df.columns else set()
                all_receivers = set(self.df['receiver'].unique()) if 'receiver' in self.df.columns else set()
                self.flagged_accounts = all_senders | all_receivers
                # Limit to first 50 accounts for demo
                self.flagged_accounts = set(list(self.flagged_accounts)[:50])
                print(f"📝 Using {len(self.flagged_accounts)} sample accounts for demo")
                
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            self.df = pd.DataFrame()
            self.flagged_accounts = set()
    
    def _filter_to_flagged_transactions_only(self):
        """Filter to ONLY transactions that caused accounts to be flagged"""
        print("🔍 Filtering to flagged transactions only...")
        
        flagged_transactions = []
        
        for _, pattern in self.flagged_df.iterrows():
            account = pattern['Account']
            pattern_type = pattern.get('Pattern_Type', 'UNKNOWN')
            fan_degree = pattern.get('Fan_Degree', 10)
            
            print(f"  • Processing {pattern_type} pattern for {account}")
            
            if pattern_type == 'FAN-OUT':
                # Get ONLY outgoing transactions that form the fan pattern
                outgoing_txns = self.df[self.df['sender'] == account].copy()
                if len(outgoing_txns) > 0:
                    # Limit to the actual fan degree from rule-based detection
                    top_receivers = outgoing_txns['receiver'].value_counts().head(int(fan_degree)).index
                    pattern_txns = outgoing_txns[outgoing_txns['receiver'].isin(top_receivers)]
                    flagged_transactions.append(pattern_txns)
                    print(f"    → Added {len(pattern_txns)} FAN-OUT transactions")
                    
            elif pattern_type == 'FAN-IN':
                # Get ONLY incoming transactions that form the fan pattern
                incoming_txns = self.df[self.df['receiver'] == account].copy()
                if len(incoming_txns) > 0:
                    # Limit to the actual fan degree from rule-based detection
                    top_senders = incoming_txns['sender'].value_counts().head(int(fan_degree)).index
                    pattern_txns = incoming_txns[incoming_txns['sender'].isin(top_senders)]
                    flagged_transactions.append(pattern_txns)
                    print(f"    → Added {len(pattern_txns)} FAN-IN transactions")
            else:
                # For unknown patterns: Get limited transactions involving this account
                account_txns = self.df[
                    (self.df['sender'] == account) | 
                    (self.df['receiver'] == account)
                ].copy()
                
                # Limit to reasonable number for analysis
                if len(account_txns) > 50:
                    account_txns = account_txns.sample(50, random_state=42)
                
                if len(account_txns) > 0:
                    flagged_transactions.append(account_txns)
                    print(f"    → Added {len(account_txns)} general transactions")
        
        if flagged_transactions:
            # Combine all flagged transactions
            combined_flagged_txns = pd.concat(flagged_transactions, ignore_index=True)
            # Remove duplicates
            combined_flagged_txns = combined_flagged_txns.drop_duplicates()
            print(f"✅ Total flagged transactions: {len(combined_flagged_txns)}")
            return combined_flagged_txns
        else:
            print("⚠️ No specific flagged transactions found, using original dataset")
            return self.df

    def _get_pattern_info_for_account(self, account):
        """Get the original pattern information that caused this account to be flagged"""
        if not hasattr(self, 'flagged_df') or self.flagged_df is None or self.flagged_df.empty:
            return {}
        
        account_pattern = self.flagged_df[self.flagged_df['Account'] == account]
        if account_pattern.empty:
            return {}
        
        pattern_info = account_pattern.iloc[0]
        pattern_type = pattern_info.get('Pattern_Type', 'UNKNOWN')
        
        return {
            'pattern_type': pattern_type,
            'fan_out_degree': pattern_info.get('Fan_Degree', 0) if pattern_type == 'FAN-OUT' else 0,
            'fan_in_degree': pattern_info.get('Fan_Degree', 0) if pattern_type == 'FAN-IN' else 0,
            'risk_score': pattern_info.get('Risk_Score', 0),
            'connection_type': pattern_info.get('Connection_Type', ''),
            'unique_currencies': pattern_info.get('Unique_Currencies', 1),
            'time_span_days': pattern_info.get('Time_Span_Days', 0),
            'transaction_count': pattern_info.get('Transaction_Count', 0)
        }

    def extract_ml_features(self):
        """Extract comprehensive features for ML analysis from flagged transactions only"""
        print("\n🔧 EXTRACTING ML FEATURES FROM FLAGGED TRANSACTIONS ONLY...")
        
        if self.df.empty:
            print("❌ No transaction data available")
            return pd.DataFrame()
        
        features_list = []
        processed_count = 0
        
        for account in list(self.flagged_accounts)[:200]:  # Limit for performance
            # Get transactions that caused this account to be flagged
            account_txns = self.df[
                (self.df['sender'] == account) | 
                (self.df['receiver'] == account)
            ].copy()
            
            if len(account_txns) < 1:  # Allow single transaction accounts
                continue
                
            processed_count += 1
            if processed_count % 10 == 0:
                print(f"  • Processed {processed_count} accounts...")
                
            # Basic transaction features from flagged transactions
            features = {
                'account': account,
                'total_transactions': len(account_txns),
                'total_amount': account_txns['amount'].sum() if len(account_txns) > 0 else 0,
                'avg_amount': account_txns['amount'].mean() if len(account_txns) > 0 else 0,
                'median_amount': account_txns['amount'].median() if len(account_txns) > 0 else 0,
                'std_amount': account_txns['amount'].std() if len(account_txns) > 1 else 0,
            }
            
            # Get original pattern information
            pattern_info = self._get_pattern_info_for_account(account)
            
            # Directional features from flagged transactions
            outgoing = account_txns[account_txns['sender'] == account]
            incoming = account_txns[account_txns['receiver'] == account]
            
            features.update({
                'outgoing_count': len(outgoing),
                'incoming_count': len(incoming),
                'unique_receivers': outgoing['receiver'].nunique() if len(outgoing) > 0 else 0,
                'unique_senders': incoming['sender'].nunique() if len(incoming) > 0 else 0,
                'out_in_ratio': len(outgoing) / max(len(incoming), 1),
                'amount_out': outgoing['amount'].sum() if len(outgoing) > 0 else 0,
                'amount_in': incoming['amount'].sum() if len(incoming) > 0 else 0,
            })
            
            # Use original pattern data from rule-based system
            features.update({
                'fan_out_degree': pattern_info.get('fan_out_degree', features['unique_receivers']),
                'fan_in_degree': pattern_info.get('fan_in_degree', features['unique_senders']),
                'pattern_type': pattern_info.get('pattern_type', 'UNKNOWN'),
                'original_risk_score': pattern_info.get('risk_score', 0),
                'is_hub': 1 if (features['unique_receivers'] > 5 or features['unique_senders'] > 5) else 0,
                'amount_variance': account_txns['amount'].var() if len(account_txns) > 1 else 0,
                'round_amounts': sum(1 for amt in account_txns['amount'] if amt % 100 == 0 and amt > 0),
            })
            
            # Currency diversity from flagged transactions only
            if 'currency' in account_txns.columns:
                currency_count = account_txns['currency'].nunique()
                features['currency_diversity'] = currency_count
                features['multi_currency'] = 1 if currency_count > 1 else 0
            else:
                features['currency_diversity'] = 1
                features['multi_currency'] = 0
            
            # Behavioral patterns from flagged transactions only
            features.update({
                'amount_concentration': self._calculate_amount_concentration(account_txns['amount']),
                'transaction_regularity': self._calculate_regularity(account_txns),
                'circular_pattern': self._detect_circular_patterns(account, account_txns),
                'layering_score': self._calculate_layering_score(account, account_txns),
            })
            
            # Network features from flagged transactions only (no networkx)
            total_connections = features['unique_receivers'] + features['unique_senders']
            features.update({
                'degree_score': total_connections / max(features['total_transactions'], 1),
                'connectivity_ratio': min(features['unique_receivers'], features['unique_senders']) / max(max(features['unique_receivers'], features['unique_senders']), 1),
                'transaction_spread': features['total_transactions'] / max(total_connections, 1)
            })
            
            features_list.append(features)
        
        self.feature_df = pd.DataFrame(features_list)
        print(f"✅ Extracted features for {len(self.feature_df)} accounts from flagged transactions only")
        return self.feature_df
    
    def _calculate_amount_concentration(self, amounts):
        """Calculate how concentrated amounts are (Gini coefficient)"""
        if len(amounts) <= 1 or amounts.sum() == 0:
            return 0
        amounts_sorted = sorted(amounts)
        n = len(amounts_sorted)
        total = sum(amounts_sorted)
        if total == 0:
            return 0
        try:
            gini = (2 * sum((i + 1) * amounts_sorted[i] for i in range(n))) / (n * total) - (n + 1) / n
            return max(0, min(1, gini))  # Ensure between 0 and 1
        except:
            return 0
    
    def _calculate_regularity(self, transactions):
        """Calculate transaction regularity score"""
        if len(transactions) <= 1:
            return 0
        amounts = transactions['amount'].values
        mean_amt = np.mean(amounts)
        if mean_amt == 0:
            return 0
        try:
            cv = np.std(amounts) / mean_amt
            return 1 / (1 + cv)  # Higher score = more regular
        except:
            return 0
    
    def _detect_circular_patterns(self, account, transactions):
        """Detect circular transaction patterns"""
        if len(transactions) < 2:
            return 0
            
        try:
            # Check for immediate back-and-forth
            outgoing = transactions[transactions['sender'] == account]
            incoming = transactions[transactions['receiver'] == account]
            
            if len(outgoing) > 0 and len(incoming) > 0:
                common_accounts = set(outgoing['receiver']) & set(incoming['sender'])
                if common_accounts:
                    circular_score = len(common_accounts) / max(len(outgoing), len(incoming), 1)
                    return min(circular_score, 1.0)
            return 0
        except:
            return 0
    
    def _calculate_layering_score(self, account, transactions):
        """Calculate layering complexity score"""
        try:
            # Count unique intermediary accounts
            all_accounts = set()
            if 'sender' in transactions.columns:
                all_accounts.update(transactions['sender'].dropna())
            if 'receiver' in transactions.columns:
                all_accounts.update(transactions['receiver'].dropna())
            all_accounts.discard(account)
            
            # More intermediaries = higher layering score
            return min(len(all_accounts) / 10.0, 1.0)
        except:
            return 0
    
    def create_training_labels(self):
        """Create training labels based on original rule-based flagging"""
        print("\n🎯 CREATING TRAINING LABELS FROM RULE-BASED FLAGS...")
        
        if self.feature_df.empty:
            print("❌ No features available for labeling")
            return
        
        labels = []
        
        for _, row in self.feature_df.iterrows():
            account = row['account']
            
            # Get original risk score from rule-based system
            pattern_info = self._get_pattern_info_for_account(account)
            original_risk = pattern_info.get('risk_score', 0)
            
            score = 0
            
            # Use rule-based decision as primary indicator
            if original_risk >= 70:  # High risk from rule-based system
                score += 4
            elif original_risk >= 50:  # Medium risk
                score += 2
            
            # Additional ML-specific indicators
            if row.get('circular_pattern', 0) > 0.3:
                score += 2
            if row.get('multi_currency', 0):
                score += 1
            if row.get('round_amounts', 0) / max(row.get('total_transactions', 1), 1) > 0.6:
                score += 2
            if row.get('fan_out_degree', 0) > 10 or row.get('fan_in_degree', 0) > 10:
                score += 2
            if row.get('layering_score', 0) > 0.5:
                score += 1
            
            # Label: 1 = Money Laundering, 0 = Legitimate Business
            labels.append(1 if score >= 4 else 0)
        
        self.feature_df['ml_label'] = labels
        ml_positive = sum(labels)
        print(f"✅ Labels created: {ml_positive} money laundering, {len(labels) - ml_positive} legitimate")
        
        # Ensure we have both classes for training
        if ml_positive == 0:
            print("⚠️ No positive cases found, creating artificial ones for training...")
            # Mark top 30% by risk score as positive
            top_count = max(1, len(self.feature_df) // 3)
            sorted_df = self.feature_df.sort_values('original_risk_score', ascending=False)
            top_indices = sorted_df.head(top_count).index
            self.feature_df.loc[top_indices, 'ml_label'] = 1
            print(f"✅ Marked {top_count} high-risk accounts as money laundering for training")
            
        elif ml_positive == len(labels):
            print("⚠️ All cases marked positive, creating negative cases for training...")
            # Mark bottom 30% as negative
            bottom_count = max(1, len(self.feature_df) // 3)
            sorted_df = self.feature_df.sort_values('original_risk_score', ascending=True)
            bottom_indices = sorted_df.head(bottom_count).index
            self.feature_df.loc[bottom_indices, 'ml_label'] = 0
            print(f"✅ Marked {bottom_count} low-risk accounts as legitimate for training")
    
    def train_ml_models(self):
        """Train multiple ML models"""
        print("\n🤖 TRAINING ML MODELS...")
        
        if self.feature_df.empty:
            print("❌ No features available for training")
            return
        
        # Prepare features
        feature_columns = [col for col in self.feature_df.columns if col not in ['account', 'ml_label', 'pattern_type']]
        X = self.feature_df[feature_columns].fillna(0)
        y = self.feature_df['ml_label']
        
        print(f"📊 Training on {len(X)} samples with {len(feature_columns)} features")
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train business classifier
        self.business_classifier.fit(X_scaled, y)
        
        # Get feature importance
        self.feature_importance = dict(zip(feature_columns, self.business_classifier.feature_importances_))
        
        # Train anomaly detector
        self.anomaly_detector.fit(X_scaled)
        
        # Train clustering model
        self.cluster_model.fit(X_scaled)
        
        self.models_trained = True
        
        # Save models
        self.save_models()
        
        print("✅ Models trained and saved successfully")
        
        # Show feature importance
        print("\n🔍 TOP IMPORTANT FEATURES:")
        sorted_features = sorted(self.feature_importance.items(), key=lambda x: x[1], reverse=True)
        for feature, importance in sorted_features[:10]:
            print(f"  • {feature}: {importance:.3f}")
    
    def save_models(self):
        """Save trained models to file"""
        try:
            feature_columns = [col for col in self.feature_df.columns if col not in ['account', 'ml_label', 'pattern_type']]
            models_dict = {
                'business_classifier': self.business_classifier,
                'anomaly_detector': self.anomaly_detector,
                'cluster_model': self.cluster_model,
                'feature_importance': self.feature_importance,
                'feature_columns': feature_columns
            }
            
            with open(self.model_file, 'wb') as f:
                pickle.dump(models_dict, f)
                
            with open(self.scaler_file, 'wb') as f:
                pickle.dump(self.scaler, f)
                
            print(f"✅ Models saved to {self.model_file} and {self.scaler_file}")
            
        except Exception as e:
            print(f"⚠️ Error saving models: {e}")
    
    def load_models(self):
        """Load trained models from file"""
        try:
            with open(self.model_file, 'rb') as f:
                models_dict = pickle.load(f)
                
            self.business_classifier = models_dict['business_classifier']
            self.anomaly_detector = models_dict['anomaly_detector'] 
            self.cluster_model = models_dict['cluster_model']
            self.feature_importance = models_dict['feature_importance']
            self.saved_feature_columns = models_dict['feature_columns']
            
            with open(self.scaler_file, 'rb') as f:
                self.scaler = pickle.load(f)
                
            self.models_trained = True
            print("✅ Models loaded successfully from saved files")
            
        except Exception as e:
            print(f"⚠️ Error loading models: {e}")
            self.models_trained = False
    
    def predict_and_flag(self):
        """Make predictions and flag suspicious accounts"""
        print("\n🚨 MAKING ML PREDICTIONS...")
        
        if self.feature_df.empty:
            print("❌ No features available for prediction")
            return pd.DataFrame()
        
        if not self.models_trained:
            print("❌ Models not trained! Please train models first.")
            return pd.DataFrame()
        
        # Use saved feature columns if models were loaded
        if hasattr(self, 'saved_feature_columns'):
            feature_columns = self.saved_feature_columns
        else:
            feature_columns = [col for col in self.feature_df.columns if col not in ['account', 'ml_label', 'pattern_type']]
        
        # Ensure all required columns exist
        for col in feature_columns:
            if col not in self.feature_df.columns:
                self.feature_df[col] = 0
        
        X = self.feature_df[feature_columns].fillna(0)
        X_scaled = self.scaler.transform(X)
        
        # Get predictions from all models
        business_pred = self.business_classifier.predict(X_scaled)
        
        # Handle predict_proba safely (FIX FOR IndexError)
        try:
            business_prob_raw = self.business_classifier.predict_proba(X_scaled)
            if business_prob_raw.shape[1] > 1:
                business_prob = business_prob_raw[:, 1]  # Prob of money laundering
            else:
                # Only one class present, use prediction values
                business_prob = business_pred.astype(float) * 0.8 + 0.1  # 0.1 for class 0, 0.9 for class 1
        except Exception as e:
            print(f"⚠️ predict_proba issue: {e}, using fallback")
            # Fallback to prediction values
            business_prob = business_pred.astype(float) * 0.8 + 0.1
        
        anomaly_pred = self.anomaly_detector.predict(X_scaled)  # -1 = anomaly
        cluster_pred = self.cluster_model.predict(X_scaled)
        
        # Combine predictions
        self.feature_df['business_classification'] = business_pred
        self.feature_df['ml_risk_score'] = business_prob * 100
        self.feature_df['anomaly_flag'] = (anomaly_pred == -1).astype(int)
        self.feature_df['cluster_id'] = cluster_pred
        
        # Create final ML flagging logic
        ml_flags = []
        risk_levels = []
        
        for _, row in self.feature_df.iterrows():
            ml_score = 0
            
            # Business classification (40% weight)
            if row['business_classification'] == 1:
                ml_score += 40
            
            # Risk probability (30% weight)  
            ml_score += row['ml_risk_score'] * 0.3
            
            # Anomaly detection (20% weight)
            if row['anomaly_flag'] == 1:
                ml_score += 20
                
            # Cluster analysis (10% weight) - assume clusters 0,1 are suspicious
            if row['cluster_id'] in [0, 1]:
                ml_score += 10
            
            # Determine risk level
            if ml_score >= 85:
                risk_level = "CRITICAL"
                flag = 1
            elif ml_score >= 70:
                risk_level = "HIGH" 
                flag = 1
            elif ml_score >= 50:
                risk_level = "MEDIUM"
                flag = 1
            elif ml_score >= 30:
                risk_level = "LOW"
                flag = 0
            else:
                risk_level = "LOW"
                flag = 0
                
            ml_flags.append(flag)
            risk_levels.append(risk_level)
        
        self.feature_df['ml_final_flag'] = ml_flags
        self.feature_df['ml_risk_level'] = risk_levels
        
        # Filter flagged accounts
        flagged_accounts = self.feature_df[self.feature_df['ml_final_flag'] == 1]
        
        print(f"✅ ML Flagged {len(flagged_accounts)} accounts out of {len(self.feature_df)}")
        
        return flagged_accounts

    def export_results(self, filename_prefix='ml_flagged_accounts'):
        """Export ML flagged accounts"""
        if self.feature_df.empty:
            print("❌ No ML analysis results to export")
            return pd.DataFrame()
            
        flagged = self.feature_df[self.feature_df['ml_final_flag'] == 1].copy()
        
        # Export ML flagged accounts
        if flagged.empty:
            print("❌ No accounts flagged by ML")
            # Export all accounts with risk scores for analysis
            all_accounts_data = []
            for _, account in self.feature_df.iterrows():
                all_accounts_data.append({
                    'Account': account['account'],
                    'ML_Risk_Level': account.get('ml_risk_level', 'LOW'),
                    'ML_Risk_Score': account.get('ml_risk_score', 0),
                    'Business_Classification': account.get('business_classification', 0),
                    'Total_Transactions': account.get('total_transactions', 0),
                    'Total_Amount': account.get('total_amount', 0),
                    'Fan_Out_Degree': account.get('fan_out_degree', 0),
                    'Fan_In_Degree': account.get('fan_in_degree', 0),
                    'Circular_Pattern': account.get('circular_pattern', 0),
                    'Layering_Score': account.get('layering_score', 0),
                    'Currency_Diversity': account.get('currency_diversity', 1),
                    'Anomaly_Flag': account.get('anomaly_flag', 0),
                    'Amount_Range_Ratio': account.get('amount_variance', 0),
                    'Temporal_Clustering': account.get('transaction_regularity', 0)
                })
            
            all_accounts_df = pd.DataFrame(all_accounts_data)
            all_accounts_filename = 'ml_all_accounts_analysis.csv'
            all_accounts_df.to_csv(all_accounts_filename, index=False)
            print(f"✅ Exported {len(all_accounts_data)} accounts analysis to {all_accounts_filename}")
            return all_accounts_df
        
        # Export flagged ML accounts
        ml_flagged_data = []
        for _, account in flagged.iterrows():
            ml_flagged_data.append({
                'Account': account['account'],
                'Risk_Level': account.get('ml_risk_level', 'LOW'),
                'Risk_Score': account.get('ml_risk_score', 0),
                'business_classification': account.get('business_classification', 0),
                'Transaction_Count': account.get('total_transactions', 0),
                'Total_Amount': account.get('total_amount', 0),
                'Fan_Degree': account.get('fan_out_degree', 0),
                'fan_in_degree': account.get('fan_in_degree', 0),
                'circular_pattern': account.get('circular_pattern', 0),
                'layering_score': account.get('layering_score', 0),
                'currency_diversity': account.get('currency_diversity', 1),
                'anomaly_flag': account.get('anomaly_flag', 0),
                'classification_text': 'Money Laundering' if account.get('business_classification', 0) == 1 else 'Legitimate Business'
            })

        ml_flagged_df = pd.DataFrame(ml_flagged_data)
        ml_flagged_filename = f'{filename_prefix}_final.csv'
        ml_flagged_df.to_csv(ml_flagged_filename, index=False)
        print(f"📁 Exported {len(ml_flagged_data)} ML-flagged accounts to {ml_flagged_filename}")

        # Also save to specific path for frontend
        export_path = "riskguard-dash-main/public"
        try:
            if not os.path.exists(export_path):
                os.makedirs(export_path, exist_ok=True)
            
            frontend_filename = os.path.join(export_path, "fan_pattern_results_combined.csv")
            ml_flagged_df.to_csv(frontend_filename, index=False)
            print(f"📁 Exported for frontend to {frontend_filename}")
        except Exception as e:
            print(f"⚠️ Could not export to frontend path: {e}")
            print("📁 Main export file available for manual copy")

        # Export detailed analysis
        detailed_data = []
        for _, account in self.feature_df.iterrows():
            detailed_data.append({
                'Account': account['account'],
                'ml_risk_level': account.get('ml_risk_level', 'LOW'),
                'ml_risk_score': account.get('ml_risk_score', 0),
                'business_classification': account.get('business_classification', 0),
                'ml_final_flag': account.get('ml_final_flag', 0),
                'Transaction_Count': account.get('total_transactions', 0),
                'Total_Amount': account.get('total_amount', 0),
                'original_risk_score': account.get('original_risk_score', 0),
                'pattern_type': account.get('pattern_type', 'UNKNOWN')
            })

        detailed_df = pd.DataFrame(detailed_data)
        detailed_filename = 'ml_detailed_analysis.csv'
        detailed_df.to_csv(detailed_filename, index=False)
        print(f"📁 Exported detailed analysis to {detailed_filename}")
        
        # Print summary for presentation
        print(f"\n📊 ML ANALYSIS SUMMARY")
        print("="*50)
        print(f"🔍 Total accounts analyzed: {len(self.feature_df)}")
        print(f"🚨 ML flagged accounts: {len(flagged)}")
        print(f"📈 Detection rate: {len(flagged)/len(self.feature_df)*100:.1f}%")
        
        if not flagged.empty:
            risk_dist = flagged['ml_risk_level'].value_counts()
            print(f"\n🎯 RISK DISTRIBUTION:")
            for risk, count in risk_dist.items():
                print(f"  • {risk}: {count} accounts")
                
            # Business classification summary
            ml_classifications = flagged['business_classification'].value_counts()
            business_count = ml_classifications.get(0, 0)
            laundering_count = ml_classifications.get(1, 0)
            print(f"\n💼 ML CLASSIFICATIONS:")
            print(f"  • Money Laundering: {laundering_count} accounts")
            print(f"  • Legitimate Business: {business_count} accounts")
            
        return ml_flagged_df

def main():
    """Main execution function"""
    print("🎯 COMPLETE MACHINE LEARNING ANTI-MONEY LAUNDERING SYSTEM")
    print("="*70)
    print("🔍 Analyzes ONLY flagged transactions from rule-based detection")
    
    try:
        # Initialize ML detector
        detector = MLAMLDetector()
        
        # Extract features from flagged transactions only
        detector.extract_ml_features()
        
        if detector.feature_df.empty:
            print("❌ No features extracted. Cannot proceed with ML analysis.")
            return None
        
        if not detector.models_trained:
            # Create training labels based on rule-based flags
            detector.create_training_labels()
            
            # Train ML models
            detector.train_ml_models()
        
        # Make predictions and flag accounts
        flagged_accounts = detector.predict_and_flag()
        
        # Export results
        detector.export_results()
        
        print(f"\n✅ ML ANALYSIS COMPLETE!")
        print("🎯 Ready for hackathon presentation!")
        print("📁 Files created:")
        print("  • ml_flagged_accounts_final.csv")
        print("  • ml_detailed_analysis.csv")
        print("  • aml_models.pkl (saved models)")
        print("  • aml_scaler.pkl (saved scaler)")
        
        return detector
        
    except Exception as e:
        print(f"❌ Error in main execution: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    # Run the complete ML pipeline
    ml_detector = main()