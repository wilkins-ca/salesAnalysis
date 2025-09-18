import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pyarrow # for working with the .ftr data file
from warnings import filterwarnings
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

filterwarnings('ignore')


# read in data
allData = pd.read_feather("Sales_data.ftr")

# first look at data
print(allData.head())
print(allData.describe())
print(allData.columns)
print(allData.isnull().sum())
print(allData.dtypes)
# 186305 total rows, cols Order ID, Product, Quantity Ordered, Price Each, Order Date, Purchase Address
# 545 nulls in each of the 6 cols; nulls comprise ~0.3% of total data, therefore we will drop them
# all cols are objects, so we will cast them appropriately later
allData = allData.dropna(how = 'all')
# duplicates?
print(f"Dupe row count = {len(allData[allData.duplicated()])}")
# 618 dupe rows, which comprise ~0.33% rows remaining after dropping nulls. 
# proportionally insignificant, therefore we will drop
allData = allData.drop_duplicates()
# remaining data shape
print(allData.shape) # 185687 rows, 6 cols

# look at month with highest sale: qty ordered * price each
def returnMonth(x):
    return x.split('/')[0]

allData['Month'] = allData['Order Date'].apply(returnMonth)
filter1 = allData['Month'] == 'Order Date'
allData = allData[~filter1]

# cast month as int, qty ordered as int, price each as float, and order date to datetime
allData['Month'] = allData['Month'].astype(int)
allData['Quantity Ordered'] = allData['Quantity Ordered'].astype(int)
allData['Price Each'] = allData['Price Each'].astype(float)

# calculate sales
allData['Sales'] = allData['Price Each'] * allData['Quantity Ordered']

# look at total sales by month
salesByMonth = allData.groupby(['Month'])['Sales'].sum()
maxSales = max(salesByMonth)
print(f"max sale value = {maxSales} in month {salesByMonth.idxmax()}")
# ^ max sale value of $4,608,295.70 in month 12 December
# plot above info
salesByMonth.plot(kind = 'bar', title = 'Sales Subtotaled by Month')
plt.tight_layout()
plt.show()

# look at which city has max orders
allData['order city'] = allData['Purchase Address'].str.split(',').str.get(1)
# frequency table
cityFreqs = pd.value_counts(allData['order city'])
print(f"city with max order count = {cityFreqs.idxmax()} with order count of {max(cityFreqs)}")
# city w max order count is San Francisco w order count of 44662
# plot above order count info
cityFreqs.plot(kind = 'pie', autopct = '%1.0f%%', title = 'Pct Total Orders by City')
plt.tight_layout()
plt.show()

# products that sold the most and probable reasons why
prodCount = allData.groupby(['Product']).agg({'Quantity Ordered':'sum','Price Each':'mean'})
prodCount = prodCount.reset_index()
print(prodCount.head())

# dual axis plot
products = prodCount['Product'].values
fig, ax1 = plt.subplots(figsize = (9, 6))

ax2 = ax1.twinx()

bars = ax1.bar(prodCount['Product'], prodCount['Quantity Ordered'], color = 'g')
line, = ax2.plot(prodCount['Product'], prodCount['Price Each'])
ax1.set_xticklabels(products, rotation = 'vertical', fontsize = 8)
ax1.set_ylabel('Order Count')
ax2.set_ylabel('Avg Price of Product')
plt.tight_layout()
handles = [bars[0],line]
labels = ['Order Count', 'Avg price of product']
handles2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(handles, labels, loc = 'upper left')
plt.show()
# ^ order counts of the most expensive products make sense as being much less 
# than the order count of the cheaper producuts

# look at the trend of the most sold products
mostSold = allData['Product'].value_counts()[0:5].index
print(mostSold)
mostSoldDf = allData[allData['Product'].isin(mostSold)]
print(mostSoldDf.groupby(['Month', 'Product']).size())

pivot = mostSoldDf.groupby(['Month', 'Product']).size().unstack()
# plot pivot table
pivot.plot(figsize = (8, 6))
plt.show()
# ^ greater order count in Oct, Nov, Dec

# check which products are most often sold together: look for same order id
dfWDupes = allData[allData['Order ID'].duplicated(keep = False)]
# ^ keeps order ids w multiple products in order
# for every order id, collect all product names under one col
dupes = dfWDupes.groupby(['Order ID'])['Product'].apply(lambda x: ','.join(x)).reset_index().rename(columns = {'Product':'groupedProducts'})
print(dupes.head())

dfMerged = dfWDupes.merge(dupes, how = 'left', on = 'Order ID')
print(dfMerged.head())
#drop the dupe order ids
noDupes = dfMerged.drop_duplicates(subset = ['Order ID'])

# plot top 5 appearing groups
plt.subplots(figsize = (9, 6))
noDupes['groupedProducts'].value_counts()[0:5].plot.pie()
plt.show()


# ==============================================================================


# profitability and margins
# no unit cost col so we assume profit margin of 30%
profmargin = 0.3
allData['Profit'] = allData['Price Each'] * profmargin
allData['Profit Margin'] = profmargin

# agg profit by product
byProd = allData.groupby('Product')['Profit'].sum().sort_values(ascending = False)
print(byProd.head(10))
# top ten most profitable items: Macbook, iphone, thinkpad, google phone, gaming monitor
# ultrawide monitor, airpods, flatscreen, bose headphones, and FHD monitor

# can we agg by region/order location? take a look at order address col to find out
print(allData['Purchase Address'].head())
# Purchase address col includes full address, street, city, state, zip, so we will look at 
# how many unique cities there are to see if it would be a granularity we want to inspect, 
# or if there are too many cities, we will aggregate by state
allData[['Street','City','StateZip']] = allData['Purchase Address'].str.split(',', expand = True)
allData['City'] = allData['City'].str.strip()
allData['State'] = allData['StateZip'].str.strip().str.split(' ').str[0]
print(allData['State'].head())
print(allData['City'].head())
print(allData['City'].unique())
print(f"# of unique cities = {len(allData['City'].unique())}")
# 9 cities: Dallas, Boston, San Francisco, Seattle, Atlanta, NYC, Portland, and Austin
# few enough that it makes sense to agg profit by city
byCity = allData.groupby('City')['Profit'].sum().sort_values(ascending = False)
print(byCity)
# San Fran, LA, and NYC top 3 most profitable cities, w SF leading by ~800k

# product demand classification (ML)

# agg product stats
prodStats = allData.groupby('Product').agg({
  'Quantity Ordered': 'sum',
  'Price Each':'mean',
  'Profit':'sum',
  'Order Date': 'nunique',
  'City':'nunique' 
})

# define target var: high demand = 1, low demand = 0
medianQtyOrdered = prodStats['Quantity Ordered'].median()
prodStats['DemandClass'] = (prodStats['Quantity Ordered'] > medianQtyOrdered).astype(int)

# train and test split and model (random forest)
x = prodStats[['Price Each', 'Profit','Order Date', 'City']]
y = prodStats['DemandClass']

xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size = 0.2, random_state = 37)
model = RandomForestClassifier(random_state = 23)
model.fit(xtrain, ytrain)

ypred = model.predict(xtest)
print(f"accuracy = {accuracy_score(ytest, ypred)}")
print("confusion matrix:")
print(confusion_matrix(ytest, ypred))
print("classification report = ")
print(classification_report(ytest, ypred))
# first two runs came back with 100% accuracy. Obviously this means something is funky. Now we try 
# some feature engineering to try and prevent possible leakage

# try a different way of calculating demand
demandByProd = allData.groupby('Product')['Quantity Ordered'].sum()
highthreshold = demandByProd.quantile(0.75)
lowthreshold = demandByProd.quantile(0.25)

def classify(q):
    if q >= highthreshold:
        return "High"
    elif q <= lowthreshold:
        return "Low"
    else:
        return "Medium" 
    
demandClass = demandByProd.apply(classify)

prodStats = prodStats.merge(demandClass.rename("demandClass"), on = 'Product')

# train and test split and model (random forest) attempt 3
x = prodStats[['Price Each', 'Profit','Order Date', 'City']]
y = prodStats['demandClass']

xtrain1, xtest1, ytrain1, ytest1 = train_test_split(x, y, test_size = 0.2, random_state = 37)
model = RandomForestClassifier(random_state = 23)
model.fit(xtrain1, ytrain1)

ypred1 = model.predict(xtest1)
print(f"accuracy = {accuracy_score(ytest1, ypred1)}")
print("confusion matrix:")
print(confusion_matrix(ytest1, ypred1))
print("classification report = ")
print(classification_report(ytest1, ypred1))

# still funky; this one came back with 100% accuracy as well. something wrong with prodStats?
print(prodStats)
# nothing's wrong with the demand class col in prodstats, or any other col, but it is quite small for ML
# we will reframe as per-month per-product demand rather than just per-product




# regional and seasonability breakdown?
# sales forecasting (ML)