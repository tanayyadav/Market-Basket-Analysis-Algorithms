# Data Mining : MidTerm Project
# Name: Tanay Yadav
# UCID: ty233
# Email_Id: ty233@njit.edu

import pandas as pd
import time
from itertools import combinations
import os
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

# pandas: To handle CSV files and tabular data
# time: To calculate how long each algorithm takes
# itertools.combinations: To generate all possible item combinations (for brute force)
# os: To access CSV files and check file paths
# mlxtend: Provides Apriori, FP-Growth, and rule generation functions

# =========================================================
# DISPLAY FUNCTION
# =========================================================
def display_results(algorithm_name, itemsets, rules, exec_time):
    print(f"\nRunning {algorithm_name} Algorithm...")
    print(f"{algorithm_name} Time: {exec_time:.4f} seconds\n")

    print(f"{algorithm_name} Results:")
    print("Frequent Itemsets:")
    if isinstance(itemsets, pd.DataFrame):
        for _, row in itemsets.iterrows():
            print(f"  Items: {set(row['itemsets'])}, Support: {row['support'] * 100:.2f}%")
    else:
        for k, v in itemsets.items():
            print(f"  Items: {set(k)}, Support: {v * 100:.2f}%")

    print("\nAssociation Rules:")
    if isinstance(rules, pd.DataFrame):
        if 'antecedents' in rules.columns and 'consequents' in rules.columns:
            for _, row in rules.iterrows():
                print(f"  Rule: {set(row['antecedents'])} -> {set(row['consequents'])}, Confidence: {row['confidence']*100:.2f}%")
        elif 'rule' in rules.columns:
            for _, row in rules.iterrows():
                print(f"  Rule: {row['rule']}, Confidence: {row['confidence']*100:.2f}%")
        else:
            print("  No rules to display.")
    else:
        for k, v in rules.items():
            print(f"  Rule: {k}, Confidence: {v*100:.2f}%")

# Purpose: To print formatted results for each algorithm (Brute Force, Apriori, FP-Growth).
#1 Shows algorithm name and execution time.
#2 Displays frequent itemsets (items + their support %).
#3 Displays association rules (antecedent → consequent + confidence %).
#4 Automatically adapts whether results are in a dictionary (Brute Force) or DataFrame (Apriori/FP-Growth).


# =========================================================
# READ CSV FUNCTION
# =========================================================
def read_csv_transactions(file_name):
    """Read CSV and return transactions as a list of lists"""
    df = pd.read_csv(file_name)
    df.columns = df.columns.str.strip()  # Remove extra spaces in headers
    if 'Items' not in df.columns:
        raise ValueError(f"'Items' column not found in {file_name}. Columns: {df.columns.tolist()}")
    transactions = df['Items'].apply(lambda x: [item.strip() for item in x.split(',')]).tolist()
    return transactions

# Purpose: Purpose: To read transaction data from your CSV files like Amazon_Transactions.csv.
#1 Reads the CSV using pandas.
#2 Checks that there’s an ‘Items’ column.
#3 Splits each line of comma-separated items into a list.
#4 Returns transactions like: [['Milk', 'Bread'], ['Eggs', 'Juice'], ['Milk', 'Butter']]


# =========================================================
# BRUTE FORCE
# =========================================================
def brute_force_algorithm(transactions, min_support):
    itemsets = {}
    items = sorted(set(i for t in transactions for i in t))
    for k in range(1, len(items)+1):
        for combo in combinations(items, k):
            count = sum(1 for t in transactions if set(combo).issubset(t))
            support = count / len(transactions)
            if support >= min_support:
                itemsets[combo] = support
    return itemsets

# Purpose: Your own implementation of frequent itemset mining — the “manual” version.
#1 Extracts all unique items.
#2 Generates every possible combination of them (1-item, 2-item, etc.).
#3 Counts how many transactions contain each combination.
#4 Calculates support for each.
#5 Keeps only those above the minimum support threshold.


# =========================================================
# RULE GENERATION FOR BRUTE FORCE
# =========================================================
def generate_rules(frequent_itemsets, min_confidence):
    rules = {}
    for itemset in frequent_itemsets:
        if len(itemset) > 1:
            for i in range(1, len(itemset)):
                for antecedent in combinations(itemset, i):
                    consequent = tuple(sorted(set(itemset) - set(antecedent)))
                    if consequent:
                        support_itemset = frequent_itemsets[itemset]
                        support_antecedent = frequent_itemsets.get(antecedent, 0)
                        if support_antecedent > 0:
                            confidence = support_itemset / support_antecedent
                            if confidence >= min_confidence:
                                rules[f"{antecedent} -> {consequent}"] = confidence
    return rules

# Purpose: To manually generate association rules from the frequent itemsets found by Brute Force.
#1 For each itemset, splits it into all possible antecedent → consequent pairs.
#2 Calculates confidence = (support of itemset) / (support of antecedent).
#3 Keeps rules meeting or exceeding min_confidence.
'''Example:
If {Milk, Bread} occurs in 50% of transactions and {Milk} occurs in 60% →
Confidence(Milk → Bread) = 0.5 / 0.6 = 83.3% '''

# =========================================================
# APRIORI USING MLXTEND
# =========================================================
def apriori_library(transactions, min_support):
    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    df = pd.DataFrame(te_ary, columns=te.columns_)
    freq_itemsets = apriori(df, min_support=min_support, use_colnames=True)
    return freq_itemsets

# Purpose: To find frequent itemsets using the optimized Apriori algorithm.
#1 Uses TransactionEncoder() to one-hot encode transactions into a binary matrix.
#2 Runs apriori() to find all frequent itemsets meeting the support threshold.
#3 Returns a DataFrame of itemsets and their support.


# =========================================================
# FP-GROWTH USING MLXTEND
# =========================================================
def fpgrowth_library(transactions, min_support):
    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    df = pd.DataFrame(te_ary, columns=te.columns_)
    freq_itemsets = fpgrowth(df, min_support=min_support, use_colnames=True)
    return freq_itemsets

# Purpose: Runs the FP-Growth algorithm, which is even faster than Apriori.
#1 Builds an FP-tree instead of scanning all combinations.
#2 Uses a compressed representation of the database.
#3 Avoids repeated dataset scans.


# =========================================================
# MAIN FUNCTION
# =========================================================
def main():
    folder = os.getcwd()  # current folder
    csv_files = {
        1: "Amazon_Transactions.csv",
        2: "BestBuy_Transactions.csv",
        3: "Generic_Transactions.csv",
        4: "Kmart_Transactions.csv",
        5: "Nike_Transactions.csv"
    }

    print("Available stores:")
    for k, v in csv_files.items():
        print(f"{k}. {v.split('_')[0]}")

    choice = int(input("Enter the number of the store you want to analyze: "))
    file_name = csv_files.get(choice)
    if not file_name or not os.path.exists(file_name):
        print(f"{file_name} not found in the current folder ({folder})")
        return

    transactions = read_csv_transactions(file_name)

    while True:
        min_support_input = float(input("Enter minimum support (1-100%): "))
        if 1 <= min_support_input <= 100:
            min_support = min_support_input / 100
            break
        else:
            print("Invalid input. Please enter a value between 1 and 100.")
        
    while True:
        min_confidence_input = float(input("Enter minimum confidence (1-100%): "))
        if 1 <= min_confidence_input <= 100:
            min_confidence = min_confidence_input / 100
            break
        else:
            print("Invalid input. Please enter a value between 1 and 100.")


    # ------------------ BRUTE FORCE ------------------
    start = time.time()
    bf_itemsets = brute_force_algorithm(transactions, min_support)
    bf_rules = generate_rules(bf_itemsets, min_confidence)
    bf_time = time.time() - start
    bf_itemsets_df = pd.DataFrame(list(bf_itemsets.items()), columns=['itemsets', 'support'])
    bf_rules_df = pd.DataFrame(list(bf_rules.items()), columns=['rule', 'confidence'])
    display_results("Brute Force", bf_itemsets_df, bf_rules_df, bf_time)

    # ------------------ APRIORI ------------------
    start = time.time()
    ap_itemsets = apriori_library(transactions, min_support)
    ap_time = time.time() - start
    
    if not ap_itemsets.empty: # only compute rules if there are frequent itemsets
        ap_rules = association_rules(ap_itemsets, metric="confidence", min_threshold=min_confidence)
    else:
        ap_rules = pd.DataFrame()  # empty DataFrame so display_results handles it
        print("\nApriori: No frequent itemsets found with the given support.")

    display_results("Apriori", ap_itemsets, ap_rules, ap_time)


    # ------------------ FP-GROWTH ------------------
    start = time.time()
    fp_itemsets = fpgrowth_library(transactions, min_support)
    fp_time = time.time() - start
    if not fp_itemsets.empty:
        fp_rules = association_rules(fp_itemsets, metric="confidence", min_threshold=min_confidence)
    else:
        fp_rules = pd.DataFrame()
        print("\nApriori: No frequent itemsets found with the given support.")

    display_results("FP-Growth", fp_itemsets, fp_rules, fp_time)


    # ------------------ Summary ------------------
    print("\nExecution Times:")
    print(f"Brute Force: {bf_time:.4f} sec")
    print(f"Apriori: {ap_time:.4f} sec")
    print(f"FP-Growth: {fp_time:.4f} sec")
    fastest = min([("Brute Force", bf_time), ("Apriori", ap_time), ("FP-Growth", fp_time)], key=lambda x: x[1])
    print(f"\nFastest Algorithm: {fastest[0]}")

# Purpose: This is the driver function that coordinates the entire program.
#1 Lists available store CSV files
#2 Prompts user to choose a dataset.
#3 Asks for support and confidence, ensuring values are between 1–100%(Loops until a valid value is given).
#4 Runs all three algorithms in sequence:Brute Force (manual), Apriori (library), FP-Growth (library).
#5 Displays itemsets, rules, and times for each.
#6 Displays itemsets, rules, and times for each.

# =========================================================
if __name__ == "__main__":
    main()
