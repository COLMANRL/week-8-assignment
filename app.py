# Full-featured Streamlit Application


import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="CORD-19 Data Explorer",
    page_icon="🦠",
    layout="wide"
)

# Set seaborn style
sns.set(style='whitegrid')

# Title and description
st.title("🦠 CORD-19 Data Explorer")
st.markdown("""
This application provides an interactive exploration of COVID-19 research papers 
from the CORD-19 dataset. Use the filters and controls below to analyze publication 
trends, top journals, and research topics.
""")

# Function to load data
@st.cache_data
def load_data():
    """Load and prepare the CORD-19 metadata"""
    try:
        df = pd.read_csv('metadata.csv')
        df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
        df['year'] = df['publish_time'].dt.year.fillna(0).astype(int)
        df['abstract_word_count'] = df['abstract'].fillna('').apply(lambda x: len(x.split()))
        return df
    except FileNotFoundError:
        st.error("⚠️ metadata.csv file not found. Please ensure the file is in the same directory as app.py")
        return None

# Load data
df = load_data()

if df is not None:
    # Sidebar filters
    st.sidebar.header("📊 Filters")
    
    # Year range filter
    valid_years = df[df['year'] > 0]['year']
    if len(valid_years) > 0:
        year_min = int(valid_years.min())
        year_max = int(valid_years.max())
        year_range = st.sidebar.slider(
            "Select Publication Year Range",
            year_min,
            year_max,
            (year_min, year_max)
        )
    else:
        st.warning("No valid publication dates found in the dataset.")
        year_range = (2019, 2022)
    
    # Source filter
    sources = ['All'] + sorted(df['source_x'].dropna().unique().tolist())
    selected_source = st.sidebar.selectbox("Select Source", sources)
    
    # Journal filter
    top_journals = ['All'] + df['journal'].value_counts().head(20).index.tolist()
    selected_journal = st.sidebar.selectbox("Select Journal", top_journals)
    
    # Apply filters
    filtered_df = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]
    
    if selected_source != 'All':
        filtered_df = filtered_df[filtered_df['source_x'] == selected_source]
    
    if selected_journal != 'All':
        filtered_df = filtered_df[filtered_df['journal'] == selected_journal]
    
    # Display metrics
    st.header("📈 Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Papers", f"{len(filtered_df):,}")
    with col2:
        st.metric("Unique Journals", f"{filtered_df['journal'].nunique():,}")
    with col3:
        st.metric("Year Range", f"{year_range[0]}-{year_range[1]}")
    with col4:
        avg_abstract = int(filtered_df['abstract_word_count'].mean())
        st.metric("Avg Abstract Words", f"{avg_abstract:,}")
    
    # Tabs for different views
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Visualizations", "📋 Data Table", "🔍 Search", "📝 Insights"])
    
    with tab1:
        st.subheader("Visualizations")
        
        # Two columns for charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Publications by Year")
            year_counts = filtered_df['year'].value_counts().sort_index()
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.bar(year_counts.index, year_counts.values, color='steelblue')
            ax.set_xlabel('Year')
            ax.set_ylabel('Number of Papers')
            ax.set_title('Publications Over Time')
            plt.xticks(rotation=45)
            st.pyplot(fig)
            plt.close()
        
        with col2:
            st.markdown("### Top 10 Journals")
            top_journals_data = filtered_df['journal'].value_counts().head(10)
            fig, ax = plt.subplots(figsize=(8, 5))
            top_journals_data.plot(kind='barh', ax=ax, color='coral')
            ax.set_xlabel('Number of Papers')
            ax.set_title('Most Active Journals')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        
        # Full-width charts
        st.markdown("### Abstract Word Count Distribution")
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.hist(filtered_df['abstract_word_count'], bins=30, color='mediumseagreen', edgecolor='black')
        ax.set_xlabel('Word Count')
        ax.set_ylabel('Frequency')
        ax.set_title('Distribution of Abstract Lengths')
        st.pyplot(fig)
        plt.close()
        
        if 'source_x' in filtered_df.columns:
            st.markdown("### Papers by Source")
            source_counts = filtered_df['source_x'].value_counts()
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.pie(source_counts.values, labels=source_counts.index, autopct='%1.1f%%', startangle=90)
            ax.set_title('Distribution of Papers by Source')
            st.pyplot(fig)
            plt.close()
    
    with tab2:
        st.subheader("Filtered Dataset")
        st.markdown(f"Showing **{len(filtered_df)}** papers")
        
        # Display options
        display_cols = st.multiselect(
            "Select columns to display",
            options=filtered_df.columns.tolist(),
            default=['title', 'authors', 'journal', 'publish_time', 'year']
        )
        
        if display_cols:
            st.dataframe(filtered_df[display_cols], use_container_width=True)
        else:
            st.warning("Please select at least one column to display")
        
        # Download button
        csv = filtered_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Filtered Data as CSV",
            data=csv,
            file_name='cord19_filtered.csv',
            mime='text/csv',
        )
    
    with tab3:
        st.subheader("Search Papers")
        search_term = st.text_input("Enter search term (searches in titles and abstracts)")
        
        if search_term:
            search_results = filtered_df[
                filtered_df['title'].str.contains(search_term, case=False, na=False) |
                filtered_df['abstract'].str.contains(search_term, case=False, na=False)
            ]
            
            st.markdown(f"Found **{len(search_results)}** papers matching '{search_term}'")
            
            for idx, row in search_results.head(10).iterrows():
                with st.expander(f"📄 {row['title'][:100]}..."):
                    st.write(f"**Authors:** {row['authors']}")
                    st.write(f"**Journal:** {row['journal']}")
                    st.write(f"**Published:** {row['publish_time']}")
                    st.write(f"**Abstract:** {row['abstract'][:500]}...")
    
    with tab4:
        st.subheader("Key Insights")
        
        # Top words in titles
        st.markdown("### Most Frequent Words in Titles")
        
        def simple_tokenize(text):
            if pd.isna(text):
                return []
            tokens = [w.strip('.,()[];:').lower() for w in str(text).split()]
            return [t for t in tokens if t and len(t) > 2]
        
        all_title_words = []
        for title in filtered_df['title'].dropna():
            all_title_words.extend(simple_tokenize(title))
        
        if all_title_words:
            top_words = Counter(all_title_words).most_common(20)
            words_df = pd.DataFrame(top_words, columns=['Word', 'Frequency'])
            
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.barh(words_df['Word'], words_df['Frequency'], color='teal')
            ax.set_xlabel('Frequency')
            ax.set_title('Top 20 Words in Paper Titles')
            ax.invert_yaxis()
            st.pyplot(fig)
            plt.close()
        
        # Statistics
        st.markdown("### Publication Statistics")
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Most Productive Years:**")
            top_years = filtered_df['year'].value_counts().head(5)
            for year, count in top_years.items():
                st.write(f"- {int(year)}: {count} papers")
        
        with col2:
            st.write("**Most Active Journals:**")
            top_journals_list = filtered_df['journal'].value_counts().head(5)
            for journal, count in top_journals_list.items():
                st.write(f"- {journal[:50]}: {count} papers")

else:
    st.info("""
    ### Getting Started
    
    To use this application:
    
    1. Download the `metadata.csv` file from the CORD-19 dataset on Kaggle
    2. Place it in the same directory as this `app.py` file
    3. Run: `streamlit run app.py`
    
    **Dataset Link:** https://www.kaggle.com/allen-institute-for-ai/CORD-19-research-challenge
    """)

# Footer
st.markdown("---")
st.markdown("Built with Streamlit 🎈 | Data from CORD-19 Dataset")