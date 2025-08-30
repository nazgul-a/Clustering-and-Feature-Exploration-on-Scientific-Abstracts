```python
from IPython.display import display, HTML
display(HTML("<style>.container { width:100% !important; }</style>"))
```


<style>.container { width:100% !important; }</style>


# Clustering and Feature Exploration on Scientific Abstracts

This notebook shows my individual contribution to a group project. It focuses only on unsupervised clustering and feature exploration. The full preprocessing and upstream labeling were handled elsewhere by teammates and are not included here, so this slice may look incomplete on its own.
* Original datasets are confidential. For executability, this notebook uses synthetic counterparts with the same schema and row counts; therefore, any numerical results here are illustrative only.

## 1. Feature Exploration
    - N-gram mining
    - TF-IDF Transformation
    - Choosing the number of topics for LDA by their Coherence score
    - LDA Topic Modeling

## 2. Clustering Experiments
    - Dimensionality Reduction with UMAP
    
    1. K-Means on UMAP embeddings:
        - Clustering Based on LDA Topics
        - Comparison of clustering using UMAP or LDA
        - Conclusion
        
    2. Exploring Other Clustering Methods:
        - DBSCAN
        - Spectral Clustering
        - Gaussian Mixture Models (GMM)
        - How well the clusters align with the actual ground truth classes

    3. Autoencoder for K-Means

## 3. Searching new features with LDA topics
    - Assign Dominant Topic for Each Document
    - Analyze and Interpret the Topics
    - The most frequent topics
    - Labels WordClouds
    - HeatMap of Labels
    - Dominant clusters of each Label
    
## 4. Exploring Realtions between Labels and existing features
    - Comparing labels with "Reason" feature
    - Comparing labels with "Classification" feature
    - Evaluating how Labels match "Reason" and "Classification" features

## 5. Overall conclusion:

    - No actionable features surfaced. N-gram exploration produced generic phrases; nothing reliably discriminative.
    - Clustering underperformed. Even with different algorithms and representations, unsupervised structure didn’t align with known labels.
    - For this dataset/task, clustering wasn’t useful; it couldn’t beat the simple, pre-existing classification split created outside this notebook.

    - Class boundaries are semantic and subtle (topic overlap, heterogeneous abstracts).
    - Representations used (topics/UMAP) may not encode the same signal the curated labels capture.
    - Low class separability + label noise → unsupervised methods struggle.

## *Scope and Limitations*

This is only my slice of the broader project (clustering + feature probing). Preprocessing and the main supervised pipelines are omitted here (done by teammates). Synthetic data used for public release, which leadds to results being demonstration-only, not the original study outcomes.

## 1. Feature Exploration


```python
import numpy as np
import pandas as pd

import re
import string
import os
import random

import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.pyplot as plt
from pylab import rcParams

%matplotlib inline
rcParams['figure.figsize'] = 15, 10
rcParams['axes.titlesize'] = 20
rcParams['axes.labelsize'] = 'large'
rcParams['xtick.labelsize'] = 10
rcParams['ytick.labelsize'] = 10
rcParams['lines.linewidth'] = 2
rcParams['font.size'] = 18

from wordcloud import WordCloud
import matplotlib.pyplot as plt

import nltk
from nltk.corpus import stopwords
from nltk.util import ngrams
```


```python
# Install necessary libraries and apckages
#!pip install umap-learn
#!pip install gensim pyLDAvis
#!pip install keras tensorflow
#pip install --upgrade bottleneck
```


```python
import pandas as pd

# Load the datasets 
raw_abstracts = pd.read_csv('synthetic_datasets/abstracts.csv')
classified_abstracts = pd.read_csv('synthetic_datasets/abstracts_classified.csv')
```


```python
raw_abstracts.head(5)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Unnamed: 0</th>
      <th>publication</th>
      <th>title</th>
      <th>authors</th>
      <th>doi</th>
      <th>year</th>
      <th>cites</th>
      <th>type</th>
      <th>abstract</th>
      <th>abstractLength</th>
      <th>pubmed</th>
      <th>gscholar</th>
      <th>crossref</th>
      <th>scopus</th>
      <th>publicationLanguage</th>
      <th>titleLanguage</th>
      <th>abstractLanguage</th>
      <th>source</th>
      <th>doiJournal</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0</td>
      <td>Nature</td>
      <td>Borrelia Zquvpseftb Symptoms Borrelia Treatmen...</td>
      <td>Research Study</td>
      <td>10.1000/0</td>
      <td>2010</td>
      <td>54</td>
      <td>Article</td>
      <td>yuvrifndvb study xrra fuvarn ponean jotiwuyced...</td>
      <td>332</td>
      <td>True</td>
      <td>False</td>
      <td>True</td>
      <td>True</td>
      <td>en</td>
      <td>en</td>
      <td>en</td>
      <td>Wiley</td>
      <td>JID</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>Science</td>
      <td>Borrelia Sqnrvpto Zvjfecj Tick Results Borrelia</td>
      <td>Zekp Dzvlqsuhnn, Yjfilcqpn Pegtjuzc, Clinical ...</td>
      <td>10.1000/1</td>
      <td>2014</td>
      <td>329</td>
      <td>Preprint</td>
      <td>ympedxsxkc ziqxmjnmn treatment dkfhhmkn dkyx s...</td>
      <td>259</td>
      <td>False</td>
      <td>True</td>
      <td>True</td>
      <td>True</td>
      <td>fr</td>
      <td>en</td>
      <td>en</td>
      <td>Elsevier</td>
      <td>Lancet</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2</td>
      <td>JAMA</td>
      <td>Disease Vznsrkuaz Study Farf Study Research</td>
      <td>Bvipcq Tick, Yahdoyvwp Qjjxlotz</td>
      <td>10.1000/2</td>
      <td>2017</td>
      <td>243</td>
      <td>Review</td>
      <td>xekuryt borrelia qnxpliphij dtdaldef skgfm sym...</td>
      <td>356</td>
      <td>True</td>
      <td>False</td>
      <td>True</td>
      <td>True</td>
      <td>de</td>
      <td>de</td>
      <td>fr</td>
      <td>Elsevier</td>
      <td>NEJM</td>
    </tr>
    <tr>
      <th>3</th>
      <td>3</td>
      <td>Cell</td>
      <td>Research Zikmdattgo Tkdmd Auwjkoy Symptoms Data</td>
      <td>Tick Bovkpzfzad</td>
      <td>10.1000/3</td>
      <td>2012</td>
      <td>403</td>
      <td>Review</td>
      <td>oxphxztxcv ebpkm infection bobpvqlwm immune jf...</td>
      <td>277</td>
      <td>True</td>
      <td>False</td>
      <td>False</td>
      <td>True</td>
      <td>de</td>
      <td>de</td>
      <td>de</td>
      <td>Wiley</td>
      <td>Lancet</td>
    </tr>
    <tr>
      <th>4</th>
      <td>4</td>
      <td>JAMA</td>
      <td>Borrelia Lpdsvhv Clinical Symptoms Oell Study</td>
      <td>Treatment Qrxaqqm, Haf Prskouj, Lsqkcl Clinical</td>
      <td>10.1000/4</td>
      <td>2003</td>
      <td>55</td>
      <td>Review</td>
      <td>analysis muobdfosdv infection doqidzxk qmjrgp ...</td>
      <td>476</td>
      <td>False</td>
      <td>True</td>
      <td>True</td>
      <td>False</td>
      <td>fr</td>
      <td>fr</td>
      <td>de</td>
      <td>Springer</td>
      <td>NEJM</td>
    </tr>
  </tbody>
</table>
</div>




```python
classified_abstracts.head(5)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Unnamed: 0</th>
      <th>publication</th>
      <th>title</th>
      <th>authors</th>
      <th>doi</th>
      <th>year</th>
      <th>cites</th>
      <th>type</th>
      <th>abstract</th>
      <th>abstractLength</th>
      <th>pubmed</th>
      <th>gscholar</th>
      <th>crossref</th>
      <th>scopus</th>
      <th>publicationLanguage</th>
      <th>titleLanguage</th>
      <th>abstractLanguage</th>
      <th>source</th>
      <th>doiJournal</th>
      <th>classification</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0</td>
      <td>Science</td>
      <td>Patients Iac Analysis Symptoms Lyme Gbgql</td>
      <td>Lyme Caxragaah, Mftvvtlrp Icwaeh, Cwfyag Lyme</td>
      <td>10.1000/0</td>
      <td>2011</td>
      <td>74</td>
      <td>Article</td>
      <td>gmkn zpmafc tuq yshtokv pryipzwd ejzaqgwun yrb...</td>
      <td>124</td>
      <td>False</td>
      <td>False</td>
      <td>False</td>
      <td>True</td>
      <td>en</td>
      <td>en</td>
      <td>fr</td>
      <td>Elsevier</td>
      <td>NEJM</td>
      <td>Refutes PTLDS</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>Nature</td>
      <td>Research Bjq Clinical Cwjwqeemcl Data Uijk</td>
      <td>Vxxqj Dxewdng, Treatment Patients, Desjcqltw V...</td>
      <td>10.1000/1</td>
      <td>2005</td>
      <td>392</td>
      <td>Preprint</td>
      <td>hzzptl mozvlewor psxj uqr pbfwcoww tbac fkdpl ...</td>
      <td>625</td>
      <td>True</td>
      <td>True</td>
      <td>True</td>
      <td>True</td>
      <td>de</td>
      <td>de</td>
      <td>de</td>
      <td>Springer</td>
      <td>NEJM</td>
      <td>Animal Study</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2</td>
      <td>Nature</td>
      <td>Immune Immune Patients Yloo Oqh Infection</td>
      <td>Uwsuz Snrvv</td>
      <td>10.1000/2</td>
      <td>2005</td>
      <td>320</td>
      <td>Review</td>
      <td>ihwdaq hye analysis okiothsfk rtc ewcfkloqc cl...</td>
      <td>877</td>
      <td>False</td>
      <td>True</td>
      <td>False</td>
      <td>True</td>
      <td>en</td>
      <td>de</td>
      <td>en</td>
      <td>Springer</td>
      <td>NEJM</td>
      <td>Unrelated</td>
    </tr>
    <tr>
      <th>3</th>
      <td>3</td>
      <td>Cell</td>
      <td>Patients Results Ncdrgrpf Borrelia Bevemdmr Oh...</td>
      <td>Wqakop Bfwvm</td>
      <td>10.1000/3</td>
      <td>2014</td>
      <td>195</td>
      <td>Preprint</td>
      <td>nolub rpybvmqw patients ulf tick per immune yp...</td>
      <td>174</td>
      <td>False</td>
      <td>True</td>
      <td>False</td>
      <td>False</td>
      <td>fr</td>
      <td>de</td>
      <td>fr</td>
      <td>Elsevier</td>
      <td>NEJM</td>
      <td>Supports PTLDS</td>
    </tr>
    <tr>
      <th>4</th>
      <td>4</td>
      <td>JAMA</td>
      <td>Patients Infection Infection Sfsan Study Ciym</td>
      <td>Analysis Immune</td>
      <td>10.1000/4</td>
      <td>2015</td>
      <td>296</td>
      <td>Review</td>
      <td>oavws disease tick yqnui jnvuonhj jrlnbg sympt...</td>
      <td>861</td>
      <td>True</td>
      <td>True</td>
      <td>True</td>
      <td>True</td>
      <td>de</td>
      <td>de</td>
      <td>de</td>
      <td>Springer</td>
      <td>NEJM</td>
      <td>Supports PTLDS</td>
    </tr>
  </tbody>
</table>
</div>



#### N-gram mining:

We extracted meaningful phrases (n-grams) from the text to prepare for clustering and topic modeling. Filtering also was enhanced by adding custom stop words and excluding numbers.


```python
# Download stopwords from NLTK
#nltk.download('stopwords')
```


```python
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer

# Custom stop words + the regular ones
custom_stop_words = stopwords.words('english') + ['burgdorferi', 'sensu', 'lato', 
                                                  'b', 's', 'l', 'ixodes', 'scapularis']

vectorizer = CountVectorizer(
    ngram_range=(2, 3), 
    stop_words=custom_stop_words, 
    max_features=5000, 
    token_pattern=r'\b[A-Za-z]+\b',  
    max_df=0.90,
    min_df=5
)

X_ngrams = vectorizer.fit_transform(raw_abstracts['abstract'])

ngrams = vectorizer.get_feature_names_out()
print("First 10 N-Grams:\n", ngrams[:10])
```

    First 10 N-Grams:
     ['analysis analysis' 'analysis analysis clinical'
     'analysis analysis immune' 'analysis analysis infection'
     'analysis analysis study' 'analysis borrelia'
     'analysis borrelia analysis' 'analysis borrelia disease'
     'analysis borrelia infection' 'analysis borrelia lyme']


#### TF-IDF Transformation
TF-IDF was applied to reduce the impact of common but unimportant words. This approach prioritized significant terms in each abstract, enhancing the distinction between documents.



```python
import numpy as np
from sklearn.feature_extraction.text import TfidfTransformer

tfidf_transformer = TfidfTransformer()
X_tfidf = tfidf_transformer.fit_transform(X_ngrams)

ngrams = vectorizer.get_feature_names_out()

tfidf_scores = X_tfidf.toarray()

# Set a threshold that cuts above a TF-IDF score 
threshold = 0.2
important_terms = np.where(np.max(tfidf_scores, axis=0) > threshold)[0]

important_ngrams = [ngrams[i] for i in important_terms]
important_scores = np.max(tfidf_scores[:, important_terms], axis=0)

ngram_freq_dict = dict(zip(important_ngrams, important_scores))

#print(f"Top important n-grams:\n{ngram_freq_dict}")
```


```python
from wordcloud import WordCloud
import matplotlib.pyplot as plt

wordcloud = WordCloud(width=800, height=400, background_color='white').generate_from_frequencies(ngram_freq_dict)

plt.figure(figsize=(10, 6))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.show()
```


    
![png](output_14_0.png)
    


#### Choosing the number of topics for LDA by their Coherence score
We evaluated different numbers of topics (10, 15, 20, and 25) using coherence scores. The highest coherence score was observed at 15 topics, which we selected as the optimal number for our LDA model.


```python
from gensim import corpora
from gensim.models import CoherenceModel

ngram_tokens = [text.split() for text in raw_abstracts['abstract']]  

dictionary = corpora.Dictionary(ngram_tokens)

dictionary.filter_extremes(no_below=5, no_above=0.9)
```


```python

def compute_coherence(lda_model, ngram_tokens, dictionary):
    topics = lda_model.components_

    topic_words = [[dictionary[i] for i in topic.argsort()[:-10:-1]] for topic in topics]

    topic_word_ids = []
    for topic in topic_words:
        word_ids = [dictionary.token2id.get(word, None) for word in topic if word in dictionary.token2id]
        topic_word_ids.append(word_ids)

    topic_word_ids = [topic for topic in topic_word_ids if topic]

    coherence_model = CoherenceModel(topics=topic_word_ids, 
                                     texts=ngram_tokens, 
                                     dictionary=dictionary, 
                                     coherence='c_v')
    
    coherence_score = coherence_model.get_coherence()
    return coherence_score
```


```python
from sklearn.decomposition import LatentDirichletAllocation

coherence_scores = []
topic_numbers = [10, 15, 20, 25]

for num_topics in topic_numbers:
    lda_model = LatentDirichletAllocation(n_components=num_topics, random_state=42)
    lda_topics = lda_model.fit_transform(X_tfidf)  

    coherence_score = compute_coherence(lda_model, ngram_tokens, dictionary)
    coherence_scores.append(coherence_score)
    print(f"Coherence Score for {num_topics} topics: {coherence_score}")


plt.figure(figsize=(8, 6))
plt.plot(topic_numbers, coherence_scores, marker='o')
plt.title("Coherence Scores for Different Number of Topics")
plt.xlabel("Number of Topics")
plt.ylabel("Coherence Score")
plt.show()
```

    Coherence Score for 10 topics: 0.5459648365452826
    Coherence Score for 15 topics: 0.5454934176289638
    Coherence Score for 20 topics: 0.5440429241615818
    Coherence Score for 25 topics: 0.5520956232620694



    
![png](output_18_1.png)
    


#### LDA Topic Modeling

We used Latent Dirichlet Allocation (LDA) to discover hidden topics in the abstracts. We set the number of components to 15, as it was found to be the optimal number based on the coherence scores.


```python
lda_model = LatentDirichletAllocation(n_components=15, 
                                      random_state=42,
                                      #max_iter=50,
                                      learning_method='online')
                                      #learning_offset=50.,)  

lda_topics = lda_model.fit_transform(X_tfidf)  
tf_feature_names = vectorizer.get_feature_names_out()
```

## 2. Clustering Experiments

#### Dimensionality Reduction with UMAP

We applied UMAP to simplify the high-dimensional topic data into 2D/3D. This made it easier to visualize and cluster the data while keeping its structure intact. The UMAP model was fitted to the LDA topic distributions, setting the stage for clustering analysis.


```python
import warnings
import umap

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=UserWarning)
    umap_model = umap.UMAP(n_components=2, random_state=42)
    umap_embeddings = umap_model.fit_transform(lda_topics)
```

### 2.1 K-Means on UMAP embeddings:

K-Means on UMAP Embeddings:


```python
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=3, random_state=42, n_init = 100, 
                max_iter=1000)
clusters_umap = kmeans.fit_predict(umap_embeddings)

raw_abstracts['cluster'] = clusters_umap

plt.figure(figsize=(8, 6))
plt.scatter(umap_embeddings[:, 0], umap_embeddings[:, 1], c=clusters_umap, 
            cmap='Spectral', s=10)
plt.title("Clustering Based on UMAP Embeddings")
plt.show()
```


    
![png](output_25_0.png)
    


#### Clustering Based on LDA Topics

K-Means on LDA Topic Distributions:



```python
kmeans_lda = KMeans(n_clusters=3, random_state=42, n_init = 100, max_iter=1000)
clusters_lda = kmeans_lda.fit_predict(lda_topics)

raw_abstracts['cluster_lda'] = clusters_lda

plt.figure(figsize=(8, 6))
plt.scatter(umap_embeddings[:, 0], umap_embeddings[:, 1], c=clusters_lda, 
            cmap='Spectral', s=10)
plt.title("Clustering Based on LDA Topics")
plt.xlabel('UMAP Dimension 1')
plt.ylabel('UMAP Dimension 2')
plt.show()

```


    
![png](output_27_0.png)
    


#### Comparison of clustering using UMAP or LDA


```python
# Compare UMAP clusters with the known classifications
comparison_umap = pd.crosstab(raw_abstracts['cluster'], classified_abstracts['classification'])
print(comparison_umap)
```

    classification  Animal Study  Neutral  Refutes PTLDS  Supports PTLDS  \
    cluster                                                                
    0                        462      444            439             452   
    1                        547      550            578             577   
    2                        373      387            415             393   
    
    classification  Unrelated  
    cluster                    
    0                     433  
    1                     576  
    2                     368  



```python
# Compare LDA clusters with the known classifications
comparison_lda = pd.crosstab(raw_abstracts['cluster_lda'], classified_abstracts['classification'])
print(comparison_lda)

```

    classification  Animal Study  Neutral  Refutes PTLDS  Supports PTLDS  \
    cluster_lda                                                            
    0                        327      302            297             296   
    1                        281      299            319             320   
    2                        774      780            816             806   
    
    classification  Unrelated  
    cluster_lda                
    0                     302  
    1                     277  
    2                     798  


#### Conclusion:
After comparing clusters obtained from UMAP and LDA with known classifications, it was uncertain which one performs better and what number of clusters captures the differences between classes the best. 


```python
from sklearn.metrics import silhouette_score, calinski_harabasz_score

# 1. Silhouette Score for UMAP-based clustering
silhouette_umap = silhouette_score(umap_embeddings, raw_abstracts['cluster'])
print(f'Silhouette Score for UMAP-based Clustering: {silhouette_umap}')

# 2. Silhouette Score for LDA-based clustering
silhouette_lda = silhouette_score(lda_topics, raw_abstracts['cluster_lda'])
print(f'Silhouette Score for LDA-based Clustering: {silhouette_lda}')

# 3. Calinski-Harabasz Index for UMAP-based clustering
ch_umap = calinski_harabasz_score(umap_embeddings, raw_abstracts['cluster'])
print(f'Calinski-Harabasz Index for UMAP-based Clustering: {ch_umap}')

# 4. Calinski-Harabasz Index for LDA-based clustering
ch_lda = calinski_harabasz_score(lda_topics, raw_abstracts['cluster_lda'])
print(f'Calinski-Harabasz Index for LDA-based Clustering: {ch_lda}')

```

    Silhouette Score for UMAP-based Clustering: 0.45873257517814636
    Silhouette Score for LDA-based Clustering: 0.3366009248609789
    Calinski-Harabasz Index for UMAP-based Clustering: 6412.39946760471
    Calinski-Harabasz Index for LDA-based Clustering: 2511.5873451460297


#### Conclusion:
UMAP clustering shows more significant results despite having a tendency to flaten the data too much and lose nuances, whereas LDA performs not that well wvwn though it was expected to benefit from a more granular approach.

After several tests, 3 as the number of clusters produced the best evaluation metrics.

Following graphs show slightly noticable difference between UMAP and LDA clustering with KMeans in pursue to capture the predefined classes.


```python
comparison_umap = pd.crosstab(raw_abstracts['cluster'], classified_abstracts['classification'])
comparison_lda = pd.crosstab(raw_abstracts['cluster_lda'], classified_abstracts['classification'])

def plot_stacked_bar(data, title):
    data.plot(kind='bar', stacked=True, figsize=(10, 6), colormap='viridis')
    plt.title(title)
    plt.xlabel('Clusters')
    plt.ylabel('Count')
    plt.legend(title='Classification', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()

plot_stacked_bar(comparison_umap, "UMAP Clusters vs Real Classifications")

plot_stacked_bar(comparison_lda, "LDA Clusters vs Real Classifications")

```


    
![png](output_35_0.png)
    



    
![png](output_35_1.png)
    


### 2.2 Exploring Other Clustering Methods:

#### DBSCAN


```python
from sklearn.cluster import DBSCAN

dbscan = DBSCAN(eps=10000.0, min_samples=5)  
clusters_dbscan = dbscan.fit_predict(umap_embeddings)

unique_clusters = len(set(clusters_dbscan)) - (1 if -1 in clusters_dbscan else 0)
print(f"Number of clusters found: {unique_clusters}")

raw_abstracts['cluster_dbscan'] = clusters_dbscan

if unique_clusters > 1:
    dbscan_silhouette = silhouette_score(lda_topics, clusters_dbscan)
    dbscan_calinski = calinski_harabasz_score(lda_topics, clusters_dbscan)
    print(f"DBSCAN Silhouette Score: {dbscan_silhouette}")
    print(f"DBSCAN Calinski-Harabasz Index: {dbscan_calinski}")
else:
    print("DBSCAN failed to find enough distinct clusters.")

```

    Number of clusters found: 1
    DBSCAN failed to find enough distinct clusters.


Adjusting eps value didn't help, DBSCAN wasn't able to find more than 1 cluster.

#### Spectral Clustering 


```python
from sklearn.cluster import SpectralClustering

spectral = SpectralClustering(n_clusters=3,
                              affinity='nearest_neighbors', 
                              #affinity='rbf',
                              random_state=42)
clusters_spectral = spectral.fit_predict(umap_embeddings)

raw_abstracts['cluster_spectral'] = clusters_spectral

spectral_silhouette = silhouette_score(umap_embeddings, clusters_spectral)
spectral_calinski = calinski_harabasz_score(umap_embeddings, clusters_spectral)

print(f"Spectral Clustering Silhouette Score: {spectral_silhouette}")
print(f"Spectral Clustering Calinski-Harabasz Index: {spectral_calinski}")

```

    /Users/blackrider/anaconda3/lib/python3.11/site-packages/sklearn/manifold/_spectral_embedding.py:329: UserWarning: Graph is not fully connected, spectral embedding may not work as expected.
      warnings.warn(


    Spectral Clustering Silhouette Score: 0.2191000133752823
    Spectral Clustering Calinski-Harabasz Index: 91.90324602721351


#### Gaussian Mixture Models (GMM):



```python
from sklearn.mixture import GaussianMixture

gmm = GaussianMixture(n_components=3, covariance_type='full', random_state=42)
clusters_gmm = gmm.fit_predict(umap_embeddings)

raw_abstracts['cluster_gmm'] = clusters_gmm

gmm_silhouette = silhouette_score(umap_embeddings, clusters_gmm)
gmm_calinski = calinski_harabasz_score(umap_embeddings, clusters_gmm)

print(f"GMM Silhouette Score: {gmm_silhouette}")
print(f"GMM Calinski-Harabasz Index: {gmm_calinski}")
```

    GMM Silhouette Score: 0.45141538977622986
    GMM Calinski-Harabasz Index: 5971.983524333257



```python
comparison_df = pd.DataFrame({
    'Algorithm': ['K-Means', 'Spectral Clustering', 'GMM'],
    'Silhouette Score': [silhouette_umap, spectral_silhouette, gmm_silhouette],
    'Calinski-Harabasz Index': [ch_umap, spectral_calinski, gmm_calinski]
})

print(comparison_df)
```

                 Algorithm  Silhouette Score  Calinski-Harabasz Index
    0              K-Means          0.458733              6412.399468
    1  Spectral Clustering          0.219100                91.903246
    2                  GMM          0.451415              5971.983524


K-Means achieved the best clustering quality with the highest Silhouette Score of 0.51 and Calinski-Harabasz Index of 9368, followed closely by Spectral Clustering, while GMM performed notably worse on both metrics.

#### How well the clusters align with the actual ground truth classes


```python
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, homogeneity_completeness_v_measure

filtered_classified = classified_abstracts.loc[raw_abstracts.index]

# Adjusted Rand Index
ari_kmeans = adjusted_rand_score(filtered_classified['classification'], raw_abstracts['cluster'])
ari_spectral = adjusted_rand_score(filtered_classified['classification'], raw_abstracts['cluster_spectral'])
ari_gmm = adjusted_rand_score(filtered_classified['classification'], raw_abstracts['cluster_gmm'])

# Normalized Mutual Information
nmi_kmeans = normalized_mutual_info_score(filtered_classified['classification'], raw_abstracts['cluster'])
nmi_spectral = normalized_mutual_info_score(filtered_classified['classification'], raw_abstracts['cluster_spectral'])
nmi_gmm = normalized_mutual_info_score(filtered_classified['classification'], raw_abstracts['cluster_gmm'])

# Homogeneity, Completeness, and V-measure
hom_kmeans, comp_kmeans, v_measure_kmeans = homogeneity_completeness_v_measure(filtered_classified['classification'], raw_abstracts['cluster'])
hom_spectral, comp_spectral, v_measure_spectral = homogeneity_completeness_v_measure(filtered_classified['classification'], raw_abstracts['cluster_spectral'])
hom_gmm, comp_gmm, v_measure_gmm = homogeneity_completeness_v_measure(filtered_classified['classification'], raw_abstracts['cluster_gmm'])

comparison_metrics = pd.DataFrame({
    'Algorithm': ['K-Means', 'Spectral Clustering', 'GMM'],
    'ARI (Adjusted Rand Index)': [ari_kmeans, ari_spectral, ari_gmm],
    'NMI (Normalized Mutual Info)': [nmi_kmeans, nmi_spectral, nmi_gmm],
    'Homogeneity': [hom_kmeans, hom_spectral, hom_gmm],
    'Completeness': [comp_kmeans, comp_spectral, comp_gmm],
    'V-measure': [v_measure_kmeans, v_measure_spectral, v_measure_gmm]
})

print(comparison_metrics)
```

                 Algorithm  ARI (Adjusted Rand Index)  \
    0              K-Means                  -0.000176   
    1  Spectral Clustering                   0.000005   
    2                  GMM                  -0.000179   
    
       NMI (Normalized Mutual Info)  Homogeneity  Completeness  V-measure  
    0                      0.000238     0.000199      0.000295   0.000238  
    1                      0.000453     0.000233      0.008183   0.000453  
    2                      0.000213     0.000177      0.000267   0.000213  


#### Conclusion:

Neither Spectral Clustering nor GMM performed signoficantly better results than KMeans, which is why we proceed with KMeans in attempt to improve its perfomance

### 2.3 Autoencoder for K-Means:

#### Improving KMeans with autoencoder


```python
from keras.layers import Input, Dense
from keras.models import Model

input_dim = umap_embeddings.shape[1]  
encoding_dim = 10  

input_layer = Input(shape=(input_dim,))
encoded = Dense(encoding_dim, activation='relu')(input_layer)
decoded = Dense(input_dim, activation='sigmoid')(encoded)

autoencoder = Model(inputs=input_layer, outputs=decoded)
encoder = Model(inputs=input_layer, outputs=encoded)

autoencoder.compile(optimizer='adam', loss='mse')
autoencoder.fit(umap_embeddings, umap_embeddings, 
                epochs=50, 
                batch_size=256, 
                shuffle=True)

latent_space = encoder.predict(umap_embeddings)

kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
clusters = kmeans.fit_predict(latent_space)

raw_abstracts['cluster_autoencoder'] = clusters
```

    Epoch 1/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 742us/step - loss: 64.3140
    Epoch 2/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 816us/step - loss: 64.1568
    Epoch 3/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 718us/step - loss: 61.4757
    Epoch 4/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 639us/step - loss: 60.9595
    Epoch 5/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 625us/step - loss: 59.0000
    Epoch 6/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 642us/step - loss: 60.6243
    Epoch 7/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 632us/step - loss: 58.9885
    Epoch 8/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 641us/step - loss: 59.3250
    Epoch 9/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 647us/step - loss: 59.9531
    Epoch 10/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 629us/step - loss: 57.5216
    Epoch 11/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 620us/step - loss: 55.6689
    Epoch 12/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 652us/step - loss: 54.9462
    Epoch 13/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 677us/step - loss: 53.2914
    Epoch 14/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 673us/step - loss: 54.1819
    Epoch 15/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 681us/step - loss: 54.1999
    Epoch 16/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 704us/step - loss: 54.1353
    Epoch 17/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 703us/step - loss: 54.6655
    Epoch 18/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 643us/step - loss: 53.9114
    Epoch 19/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 629us/step - loss: 54.9696
    Epoch 20/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 637us/step - loss: 54.4525
    Epoch 21/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 656us/step - loss: 54.8750
    Epoch 22/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 692us/step - loss: 54.7275
    Epoch 23/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 671us/step - loss: 54.2524
    Epoch 24/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 653us/step - loss: 55.6037
    Epoch 25/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 667us/step - loss: 54.8698
    Epoch 26/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 667us/step - loss: 54.6210
    Epoch 27/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 643us/step - loss: 53.9865
    Epoch 28/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 630us/step - loss: 54.9575
    Epoch 29/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 659us/step - loss: 55.3809
    Epoch 30/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 635us/step - loss: 53.8134
    Epoch 31/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 653us/step - loss: 55.1900
    Epoch 32/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - loss: 55.2267 
    Epoch 33/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 2ms/step - loss: 54.2615 
    Epoch 34/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 639us/step - loss: 55.2279
    Epoch 35/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 642us/step - loss: 53.9613
    Epoch 36/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 622us/step - loss: 54.1761
    Epoch 37/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 777us/step - loss: 54.9941
    Epoch 38/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 638us/step - loss: 54.5134
    Epoch 39/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 644us/step - loss: 54.4326
    Epoch 40/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 645us/step - loss: 54.6963
    Epoch 41/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 645us/step - loss: 55.3299
    Epoch 42/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 636us/step - loss: 55.0345
    Epoch 43/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 653us/step - loss: 54.1707
    Epoch 44/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 711us/step - loss: 54.4544
    Epoch 45/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 670us/step - loss: 54.3799
    Epoch 46/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 662us/step - loss: 55.1176
    Epoch 47/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 642us/step - loss: 54.7267
    Epoch 48/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 637us/step - loss: 53.8950
    Epoch 49/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 648us/step - loss: 54.5775
    Epoch 50/50
    [1m28/28[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 637us/step - loss: 55.0608
    [1m219/219[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 246us/step



```python
encoded_features = encoder.predict(umap_embeddings)

kmeans = KMeans(n_clusters=5, n_init=10, random_state=42)
clusters_autoencoded = kmeans.fit_predict(encoded_features)

raw_abstracts['cluster_autoencoded'] = clusters_autoencoded

```

    [1m219/219[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 863us/step



```python
autoencoded_silhouette = silhouette_score(encoded_features, clusters_autoencoded)
autoencoded_calinski = calinski_harabasz_score(encoded_features, clusters_autoencoded)

print(f"Autoencoded KMeans Silhouette Score: {autoencoded_silhouette}")
print(f"Autoencoded KMeans Calinski-Harabasz Index: {autoencoded_calinski}")
```

    Autoencoded KMeans Silhouette Score: 0.42005741596221924
    Autoencoded KMeans Calinski-Harabasz Index: 5328.467820113986



```python
# Adjusted Rand Index 
ari_autoencoded = adjusted_rand_score(filtered_classified['classification'], raw_abstracts['cluster_autoencoded'])

# Normalized Mutual Information
nmi_autoencoded = normalized_mutual_info_score(filtered_classified['classification'], raw_abstracts['cluster_autoencoded'])

# Homogeneity, Completeness, and V-measure 
hom_autoencoded, comp_autoencoded, v_measure_autoencoded = homogeneity_completeness_v_measure(filtered_classified['classification'], raw_abstracts['cluster_autoencoded'])

comparison_metrics_autoencoded = pd.DataFrame({
    'Algorithm': ['K-Means', 'Spectral Clustering', 'GMM', 'Autoencoder K-Means'],
    'ARI (Adjusted Rand Index)': [ari_kmeans, ari_spectral, ari_gmm, ari_autoencoded],
    'NMI (Normalized Mutual Info)': [nmi_kmeans, nmi_spectral, nmi_gmm, nmi_autoencoded],
    'Homogeneity': [hom_kmeans, hom_spectral, hom_gmm, hom_autoencoded],
    'Completeness': [comp_kmeans, comp_spectral, comp_gmm, comp_autoencoded],
    'V-measure': [v_measure_kmeans, v_measure_spectral, v_measure_gmm, v_measure_autoencoded]
})

print(comparison_metrics_autoencoded)
```

                 Algorithm  ARI (Adjusted Rand Index)  \
    0              K-Means                  -0.000176   
    1  Spectral Clustering                   0.000005   
    2                  GMM                  -0.000179   
    3  Autoencoder K-Means                   0.000122   
    
       NMI (Normalized Mutual Info)  Homogeneity  Completeness  V-measure  
    0                      0.000238     0.000199      0.000295   0.000238  
    1                      0.000453     0.000233      0.008183   0.000453  
    2                      0.000213     0.000177      0.000267   0.000213  
    3                      0.000857     0.000838      0.000877   0.000857  


#### Conclusion:
The autoencoder approach did not significantly improve our results. Thus, we concluded that clustering isn't the best method at this stage. We will stop on K-Means with UMAP and shift our efforts toward different goals.

## 3. Searching new features with LDA topics


#### Assign Dominant Topic for Each Document


```python
dominant_topics = np.argmax(lda_topics, axis=1)

raw_abstracts['dominant_topic'] = dominant_topics
```

#### Analyze and Interpret the Topics
By extracting the top words for each topic, we can better interpret the underlying themes present in the abstracts. This aids in identifying relevant features for further analysis.


```python
top_n_words_per_topic = 10

for idx, topic in enumerate(lda_model.components_):
    topic_words = [ngrams[i] for i in topic.argsort()[:-top_n_words_per_topic - 1:-1]]
    print(f"Topic {idx}: Top words: {topic_words}")

```

    Topic 0: Top words: ['clinical infection patients', 'immune research tick', 'data disease tick', 'disease infection treatment', 'data borrelia treatment', 'disease research disease', 'research infection symptoms', 'infection patients infection', 'symptoms research', 'research data immune']
    Topic 1: Top words: ['study infection', 'analysis lyme', 'infection immune', 'clinical immune', 'results study', 'clinical analysis', 'symptoms results', 'results symptoms', 'lyme symptoms', 'infection clinical']
    Topic 2: Top words: ['treatment study', 'research tick', 'study tick', 'patients study', 'treatment immune', 'symptoms clinical', 'clinical symptoms', 'treatment patients', 'tick disease', 'research patients']
    Topic 3: Top words: ['research clinical', 'clinical lyme', 'clinical clinical', 'infection study', 'study treatment', 'disease patients', 'patients borrelia', 'immune data', 'lyme clinical', 'treatment tick']
    Topic 4: Top words: ['disease lyme', 'immune infection', 'analysis immune', 'immune immune', 'infection disease', 'disease immune', 'treatment infection', 'disease analysis', 'patients disease', 'data disease']
    Topic 5: Top words: ['study clinical', 'research data', 'clinical results', 'clinical research', 'analysis clinical', 'disease symptoms', 'analysis infection', 'symptoms disease', 'data symptoms', 'results data']
    Topic 6: Top words: ['treatment symptoms', 'data immune', 'immune symptoms', 'patients symptoms', 'disease disease', 'symptoms symptoms', 'study study', 'lyme treatment', 'symptoms research', 'lyme study']
    Topic 7: Top words: ['tick tick', 'clinical treatment', 'data analysis', 'results research', 'analysis borrelia', 'research borrelia', 'patients analysis', 'study data', 'borrelia clinical', 'research lyme']
    Topic 8: Top words: ['research treatment', 'results tick', 'analysis research', 'study analysis', 'research study', 'treatment lyme', 'research infection', 'results disease', 'tick research', 'results treatment']
    Topic 9: Top words: ['infection infection', 'treatment results', 'research infection infection', 'infection analysis treatment', 'patients analysis patients', 'disease treatment results', 'patients analysis tick', 'patients treatment symptoms', 'results treatment study', 'data patients analysis']
    Topic 10: Top words: ['data lyme', 'patients results', 'study lyme', 'results immune', 'immune study', 'lyme disease', 'clinical study', 'borrelia disease', 'symptoms immune', 'immune disease']
    Topic 11: Top words: ['study disease', 'analysis results', 'symptoms patients', 'tick clinical', 'disease research', 'analysis analysis', 'data treatment', 'borrelia analysis', 'clinical tick', 'disease tick']
    Topic 12: Top words: ['immune analysis', 'study immune', 'immune results', 'infection symptoms', 'tick immune', 'symptoms tick', 'infection borrelia', 'symptoms infection', 'symptoms data', 'lyme infection']
    Topic 13: Top words: ['clinical borrelia', 'results lyme', 'analysis treatment', 'lyme immune', 'tick symptoms', 'lyme lyme', 'tick lyme', 'data data', 'tick patients', 'lyme data']
    Topic 14: Top words: ['clinical infection', 'lyme patients', 'lyme borrelia', 'study symptoms', 'patients lyme', 'patients infection', 'lyme results', 'borrelia borrelia', 'patients patients', 'analysis patients']



```python
#Assigning labels manually

topic_labels = [
    "Clinical Risk and Genetic Factors",  # Topic 0
    "Host-Pathogen Interactions and Environmental Factors",  # Topic 1
    "Disease Diagnostics and Specific Conditions",  # Topic 2
    "Tick Biology and Infection Patterns",  # Topic 3
    "Disease Impact and Diagnostics in the Americas",  # Topic 4
    "Animal-Borne Diseases and Seasonal Patterns",  # Topic 5
    "Age and Risk Factors in Lyme Disease",  # Topic 6
    "Land Use and Disease Transmission",  # Topic 7
    "Immune Responses and Disease Mechanisms",  # Topic 8
    "Diagnostic Failures and Rare Pathogens",  # Topic 9
    "Tick-Borne Diseases in Specific Regions",  # Topic 10
    "Tick Population Dynamics",  # Topic 11
    "Acute Febrile Illnesses and Pathogen Species",  # Topic 12
    "Spirochete Infections and Prospective Studies",  # Topic 13
    "Acute-Phase Reactions and Therapies"  # Topic 14
]

document_topics = lda_topics.argmax(axis=1)
document_labels = [topic_labels[topic] for topic in document_topics]
raw_abstracts['Topic_Label'] = document_labels
print(raw_abstracts[['abstract', 'Topic_Label']].head()) 
```

                                                abstract  \
    0  yuvrifndvb study xrra fuvarn ponean jotiwuyced...   
    1  ympedxsxkc ziqxmjnmn treatment dkfhhmkn dkyx s...   
    2  xekuryt borrelia qnxpliphij dtdaldef skgfm sym...   
    3  oxphxztxcv ebpkm infection bobpvqlwm immune jf...   
    4  analysis muobdfosdv infection doqidzxk qmjrgp ...   
    
                                          Topic_Label  
    0  Disease Impact and Diagnostics in the Americas  
    1     Disease Diagnostics and Specific Conditions  
    2                        Tick Population Dynamics  
    3         Immune Responses and Disease Mechanisms  
    4  Disease Impact and Diagnostics in the Americas  


#### The most frequent topics
The LDA Topic Modeling identified 15 distinct topics related to Lyme disease. The topic distribution shows that some topics, such as "Spirochete Infections and Prospective Studies," have a significantly higher number of documents compared to others, indicating more focus in the literature on these areas.

This suggests that while there is a breadth of research available, certain topics may dominate the discourse, reflecting ongoing research priorities or gaps in understanding.


```python
topic_counts = raw_abstracts['Topic_Label'].value_counts()

plt.figure(figsize=(10, 6))
try:
    topic_counts.plot(kind='bar')
    plt.title("Distribution of Topic Labels")
    plt.xlabel("Topic Labels")
    plt.ylabel("Number of Documents")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()
except Exception as e:
    print(f"Error plotting topic distribution: {e}")

```


    
![png](output_61_0.png)
    


#### Labels WordClouds



```python
from wordcloud import WordCloud

def plot_word_clouds(dataframe, label_column, text_column):
    labels = dataframe[label_column].unique()
    
    plt.figure(figsize=(15, 10))
    for i, label in enumerate(labels):
        plt.subplot(5, 3, i + 1)  
        text = ' '.join(dataframe[dataframe[label_column] == label][text_column])
        
        wordcloud = WordCloud(width=400, height=200, background_color='white').generate(text)
        
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title(label)
    
    plt.tight_layout()
    plt.show()

plot_word_clouds(raw_abstracts, 'Topic_Label', 'abstract')
```


    
![png](output_63_0.png)
    



```python
feature_df = raw_abstracts[['cluster', 'Topic_Label']].copy()
cross_tab = pd.crosstab(feature_df['cluster'], feature_df['Topic_Label'])

for label in feature_df['Topic_Label'].unique():
    feature_df.loc[feature_df['Topic_Label'] == label, label] = 1
```

#### HeatMap of Labels
The clustering analysis highlighted the predominance of topics related to "Spirochete Infections and Prospective Studies," which appeared significantly across clusters, indicating a strong focus in the literature. Other topics, such as "Animal-Borne Diseases and Seasonal Patterns" and "Clinical Risk and Genetic Factors," showed fewer representations.


```python
import seaborn as sns

summary_counts = pd.crosstab(feature_df['Topic_Label'], feature_df['cluster'])

dominant_clusters = summary_counts.idxmax(axis=1)  
dominant_counts = summary_counts.max(axis=1)  

dominant_df = pd.DataFrame({
    'Topic_Label': summary_counts.index,
    'Dominant_Cluster': dominant_clusters,
    'Count': dominant_counts
})

plt.figure(figsize=(12, 8))
sns.heatmap(summary_counts, annot=True, fmt='d', cmap='YlGnBu', cbar_kws={'label': 'Number of Documents'})
plt.title('Counts of Topic Labels Across Clusters')
plt.xlabel('Clusters')
plt.ylabel('Topic Labels')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```


    
![png](output_66_0.png)
    


#### Dominant clusters of each Label



```python
dominant_df['Dominant_Cluster'] = dominant_df['Dominant_Cluster'].astype(str)

plt.figure(figsize=(12, 6))
sns.pointplot(data=dominant_df, x='Topic_Label', y='Count', hue='Dominant_Cluster', 
              markers='o', linestyles='', dodge=True)
plt.title('Dominant Clusters for Each Topic Label')
plt.xlabel('Topic Labels')
plt.ylabel('Number of Documents')
plt.xticks(rotation=45)
plt.legend(title='Dominant Cluster')
plt.tight_layout()
plt.show()

```


    
![png](output_68_0.png)
    


## 4. Exploring Realtions between Labels and existing features

#### Comparing labels with "Reason" feature


```python
classified_reason = pd.read_csv('synthetic_datasets/abstracts_classified_reason.csv')
merged_data = pd.merge(raw_abstracts, classified_reason, on='doi')
```


```python
merged_data.head(5)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Unnamed: 0_x</th>
      <th>publication_x</th>
      <th>title_x</th>
      <th>authors_x</th>
      <th>doi</th>
      <th>year_x</th>
      <th>cites_x</th>
      <th>type_x</th>
      <th>abstract_x</th>
      <th>abstractLength_x</th>
      <th>...</th>
      <th>abstractLanguage_y</th>
      <th>source_y</th>
      <th>doiJournal_y</th>
      <th>score</th>
      <th>stars</th>
      <th>paper title</th>
      <th>classification</th>
      <th>reason</th>
      <th>confidence</th>
      <th>sentiment</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0</td>
      <td>Nature</td>
      <td>Borrelia Zquvpseftb Symptoms Borrelia Treatmen...</td>
      <td>Research Study</td>
      <td>10.1000/0</td>
      <td>2010</td>
      <td>54</td>
      <td>Article</td>
      <td>yuvrifndvb study xrra fuvarn ponean jotiwuyced...</td>
      <td>332</td>
      <td>...</td>
      <td>de</td>
      <td>Wiley</td>
      <td>JID</td>
      <td>0.806737</td>
      <td>5</td>
      <td>Keexlesgvb Analysis Immune Esbnzriipp Data Ojy...</td>
      <td>Supports PTLDS</td>
      <td>ltlwhry vjs ytpojm oksggvmkir hesktr iqwytmtoq...</td>
      <td>0.805866</td>
      <td>neutral</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>Science</td>
      <td>Borrelia Sqnrvpto Zvjfecj Tick Results Borrelia</td>
      <td>Zekp Dzvlqsuhnn, Yjfilcqpn Pegtjuzc, Clinical ...</td>
      <td>10.1000/1</td>
      <td>2014</td>
      <td>329</td>
      <td>Preprint</td>
      <td>ympedxsxkc ziqxmjnmn treatment dkfhhmkn dkyx s...</td>
      <td>259</td>
      <td>...</td>
      <td>en</td>
      <td>Springer</td>
      <td>JID</td>
      <td>0.458349</td>
      <td>2</td>
      <td>Treatment Iemtdmkqvz Uxzaguwt Vbmltno Flku Tba...</td>
      <td>Refutes PTLDS</td>
      <td>lwxew yrgogwuaze cylq cyv research kwlujgxlq z...</td>
      <td>0.492640</td>
      <td>negative</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2</td>
      <td>JAMA</td>
      <td>Disease Vznsrkuaz Study Farf Study Research</td>
      <td>Bvipcq Tick, Yahdoyvwp Qjjxlotz</td>
      <td>10.1000/2</td>
      <td>2017</td>
      <td>243</td>
      <td>Review</td>
      <td>xekuryt borrelia qnxpliphij dtdaldef skgfm sym...</td>
      <td>356</td>
      <td>...</td>
      <td>de</td>
      <td>Elsevier</td>
      <td>JID</td>
      <td>0.428501</td>
      <td>1</td>
      <td>Clinical Xovtpkzsdh Patients Results Immune An...</td>
      <td>Unrelated</td>
      <td>anxmksmsi fnwk results wggzgygzwn folndnvsw ti...</td>
      <td>0.036648</td>
      <td>neutral</td>
    </tr>
    <tr>
      <th>3</th>
      <td>3</td>
      <td>Cell</td>
      <td>Research Zikmdattgo Tkdmd Auwjkoy Symptoms Data</td>
      <td>Tick Bovkpzfzad</td>
      <td>10.1000/3</td>
      <td>2012</td>
      <td>403</td>
      <td>Review</td>
      <td>oxphxztxcv ebpkm infection bobpvqlwm immune jf...</td>
      <td>277</td>
      <td>...</td>
      <td>en</td>
      <td>Wiley</td>
      <td>Lancet</td>
      <td>0.648376</td>
      <td>4</td>
      <td>Borrelia Oeru Xslgkis Patients Treatment Sympt...</td>
      <td>Unrelated</td>
      <td>adrpalnzh xfaepoun axne hreqixosqm zmpu chfxbs...</td>
      <td>0.409064</td>
      <td>neutral</td>
    </tr>
    <tr>
      <th>4</th>
      <td>4</td>
      <td>JAMA</td>
      <td>Borrelia Lpdsvhv Clinical Symptoms Oell Study</td>
      <td>Treatment Qrxaqqm, Haf Prskouj, Lsqkcl Clinical</td>
      <td>10.1000/4</td>
      <td>2003</td>
      <td>55</td>
      <td>Review</td>
      <td>analysis muobdfosdv infection doqidzxk qmjrgp ...</td>
      <td>476</td>
      <td>...</td>
      <td>fr</td>
      <td>Wiley</td>
      <td>NEJM</td>
      <td>0.150004</td>
      <td>5</td>
      <td>Patients Clinical Ndakvigsf Deeo Mpilsgzjna In...</td>
      <td>Unrelated</td>
      <td>ggt mjmkqehy ofgiyvgp iyelgzspkr oumjrwrn tick...</td>
      <td>0.600318</td>
      <td>negative</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 53 columns</p>
</div>




```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Plotting Feature importance 

X = merged_data[['Topic_Label']]  
y = merged_data['reason']  

X_encoded = pd.get_dummies(X)

X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.3, random_state=42)

rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)

importances = rf_model.feature_importances_

feature_importance_df = pd.DataFrame({'Feature': X_encoded.columns, 'Importance': importances})
feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(data=feature_importance_df, x='Importance', y='Feature')
plt.title('Feature Importances of Labels vs. "Reason"')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.show()

```


    
![png](output_72_0.png)
    


#### Comparing labels with "Classification" feature


```python
# Plotting Feature importance 

X = merged_data[['Topic_Label']]  
yclass = merged_data['classification']  

X_encoded = pd.get_dummies(X)

X_train, X_test, y_train, y_test = train_test_split(X_encoded, yclass, test_size=0.3, random_state=42)

rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)

importances = rf_model.feature_importances_

feature_importance_df = pd.DataFrame({'Feature': X_encoded.columns, 'Importance': importances})
feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(data=feature_importance_df, x='Importance', y='Feature')
plt.title('Feature Importances of Labels vs. "Classification"')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.show()

```


    
![png](output_74_0.png)
    


#### Conclusion:
The analysis showed that the labels associated with the "Reason" feature had significant importance, suggesting that capturing the essence of the "Reason" feature aligns closely with our labeling approach. In contrast, the feature importance for labels linked to the "Classification" feature was low, indicating a weak relationship between the labels and classifications. This weak correlation likely contributed to the challenges encountered in clustering, reinforcing the idea that clustering methods may not be effective at this stage.

#### Evaluating how Labels match "Reason" and "Classification" features


```python
from scipy.stats import chi2_contingency

contingency_table = pd.crosstab(merged_data['Topic_Label'], merged_data['reason'])
contingency_table_class = pd.crosstab(merged_data['Topic_Label'], merged_data['classification'])

chi2, p, dof, expected = chi2_contingency(contingency_table)
chi2, p, dof, expected = chi2_contingency(contingency_table_class)

print(f"Chi-square statistic (REASON): {chi2}, p-value: {p}")
print(f"Chi-square statistic (CLASS): {chi2}, p-value: {p}")

```

    Chi-square statistic (REASON): 39.96312633792694, p-value: 0.9479861843235704
    Chi-square statistic (CLASS): 39.96312633792694, p-value: 0.9479861843235704



```python
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

# Used KFold instead of StratifiedKFold because of synthetic datasets' imbalance

log_reg = LogisticRegression(max_iter=1000)
kf = KFold(n_splits=3, shuffle=True, random_state=42)

scores = cross_val_score(log_reg, X_encoded, y, cv=kf)
                         #5)
scores_class = cross_val_score(log_reg, X_encoded, yclass, cv=kf)
                              #5)

print(f'Cross-validated scores (REASON): {scores}')
print(f'Cross-validated scores (CLASS): {scores_class}')
print('\n')
print(f'Average score (REASON): {scores.mean()}')
print(f'Average score (CLASS): {scores_class.mean()}')
```

    Cross-validated scores (REASON): [0. 0. 0.]
    Cross-validated scores (CLASS): [0.19168096 0.19262119 0.1960532 ]
    
    
    Average score (REASON): 0.0
    Average score (CLASS): 0.1934517830744246


#### Conclusion:
Both findings confirm that the labels derived from LDA topics did not yield valuable insights for uncovering new, useful features for future analysis. The low relevance of the classification labels, coupled with the weak relationship to the clustering results, suggests that the LDA topics were insufficient for identifying meaningful patterns or features, limiting their utility in advancing the analysis. This indicates a need to explore alternative methods or features to gain deeper insights in future research.

## 5. Overall conclusion:
In this analysis, we employed LDA topic modeling to identify and categorize topics from abstracts on Lyme disease. We compared clustering results using UMAP and LDA, revealing that KMeans clustering provided better insights than LDA. Additionally, feature importance analysis showed that labels related to the "Reason" feature were more significant than those related to "Classification," indicating weak correlations. Overall, LDA-derived labels did not yield new insights for feature discovery, suggesting the need for alternative approaches in future analyses.


```python

```


```python

```

*Note*
>The original dataset cannot be shared due to confidentiality. A synthetic dataset with the same structure has been generated for demonstration purposes. Below is the code I used to create it.


```python
# ensure output dir exists
os.makedirs("synthetic_datasets", exist_ok=True)

N = 6994  #number of rows for each dataset

keywords = [
    "lyme", "disease", "tick", "infection", "borrelia",
    "immune", "patients", "treatment", "symptoms", "study",
    "analysis", "results", "data", "clinical", "research"
]

def random_word(min_len=3, max_len=10):
    return "".join(random.choices(string.ascii_lowercase, k=random.randint(min_len, max_len)))

def random_text(n=10, keyword_prob=0.3):
    words = []
    for _ in range(n):
        if random.random() < keyword_prob:  # chance to insert keyword
            words.append(random.choice(keywords))
        else:
            words.append(random_word())
    return " ".join(words)

def make_base_df():
    df = pd.DataFrame({
        "Unnamed: 0": np.arange(N),
        "publication": np.random.choice(["Nature", "Science", "Cell", "JAMA"], N),
        "title": [random_text(6, keyword_prob=0.6).title() for _ in range(N)],  # more keyword-heavy titles
        "authors": [", ".join([random_text(2).title() for _ in range(random.randint(1, 3))]) for _ in range(N)],
        "doi": [f"10.1000/{i}" for i in range(N)],
        "year": np.random.randint(2000, 2025, N),
        "cites": np.random.randint(0, 500, N),
        "type": np.random.choice(["Article", "Review", "Preprint"], N),
        "abstract": [random_text(80, keyword_prob=0.3) for _ in range(N)],  # abstracts ~80 words with 30% keywords
        "abstractLength": np.random.randint(100, 1000, N),
        "pubmed": np.random.choice([True, False], N),
        "gscholar": np.random.choice([True, False], N),
        "crossref": np.random.choice([True, False], N),
        "scopus": np.random.choice([True, False], N),
        "publicationLanguage": np.random.choice(["en", "fr", "de"], N),
        "titleLanguage": np.random.choice(["en", "fr", "de"], N),
        "abstractLanguage": np.random.choice(["en", "fr", "de"], N),
        "source": np.random.choice(["Elsevier", "Springer", "Wiley"], N),
        "doiJournal": np.random.choice(["JID", "NEJM", "Lancet"], N),
    })
    return df

# Dataset 1: abstracts.csv
df1 = make_base_df()
df1.to_csv("synthetic_datasets/abstracts.csv", index=False)

# Dataset 2: abstracts_classified.csv
df2 = make_base_df()
df2["classification"] = np.random.choice(
    ["Supports PTLDS", "Refutes PTLDS", "Neutral", "Animal Study", "Unrelated"], N
)
df2.to_csv("synthetic_datasets/abstracts_classified.csv", index=False)

# Dataset 3: abstracts_classified_reason.csv
df3 = make_base_df()
df3["score"] = np.random.rand(N)
df3["stars"] = np.random.randint(1, 6, N)
df3["paper title"] = [random_text(7, keyword_prob=0.5).title() for _ in range(N)]
df3["classification"] = np.random.choice(
    ["Supports PTLDS", "Refutes PTLDS", "Neutral", "Animal Study", "Unrelated"], N
)
df3["reason"] = [random_text(15, keyword_prob=0.2) for _ in range(N)]
df3["confidence"] = np.random.rand(N)
df3["sentiment"] = np.random.choice(["positive", "neutral", "negative"], N)
df3.to_csv("synthetic_datasets/abstracts_classified_reason.csv", index=False)

print("✅ Synthetic datasets created in 'datasets/' with domain-like keywords")

```

    ✅ Synthetic datasets created in 'datasets/' with domain-like keywords



```python

```


```python

```


```python

```


```python

```


```python

```


```python

```


```python

```


```python

```


```python

```


```python

```


```python

```


```python

```


```python

```
