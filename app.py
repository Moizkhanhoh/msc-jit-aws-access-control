import pandas as pd  # tables for reading the results CSVs
import streamlit as st  # the web app framework for the demo
import core  # our own code: classifiers, checker and profiles
from core import ACTIONS, ROOT, Grant, check, keyword, resource_for, train  # the pieces the demo needs from core.py
st.set_page_config(page_title='AWS task classification research',layout='wide')  # browser tab title, wide layout
st.title('Task classification and JIT access decisions')  # the big heading at the top
st.caption('Local synthetic research simulation | No AWS operations')  # the small line under the title
# load() — trains the approved model once on the training split and keeps it in
# memory, so the demo page stays fast instead of retraining on every click.
@st.cache_resource  # train the model once and reuse it, so the page stays fast
def load(): return train()  # train the approved model on the training split
data,model=load()  # the full data and the trained model, ready for the demo
tab1,tab2,tab3=st.tabs(['Live demonstration','Measured results','Dataset and limitations'])  # three tabs across the top
with tab1:  # --- Tab 1: Live demonstration ---
    text=st.text_input('Task request','Please stop the instance now')  # a box to type a request, with a default example
    method=st.selectbox('Classifier',['Keyword','TFIDF_LR'])  # choose the classifier
    threshold=st.slider('Optional abstention threshold (0 = always answer; extension, not in approved scope)',0.0,0.7,0.0,0.05)  # confidence slider; 0 means always answer
    if method=='Keyword': pred=core.keyword_or_reject(text) if threshold>0 else keyword(text)  # keyword: refuse if a threshold is set and nothing matches, else forced choice
    else: pred=core.predict_or_reject(model,[text],threshold)[0]  # TF-IDF: refuse if confidence is below the threshold
    st.write('Proposed action:',pred)  # show the proposed action on screen
    if method!='Keyword': st.write('Maximum model probability (not a security guarantee):',float(model.predict_proba([text]).max()))  # show the model's confidence (TF-IDF only)
    allowed=st.multiselect('Trusted allowed actions',ACTIONS,default=['ec2:StopInstances'])  # pick which actions the grant allows
    target=st.text_input('Requested resource',resource_for('ec2:StopInstances'))  # the resource the request is about
    trusted=st.text_input('Trusted resource',resource_for('ec2:StopInstances'))  # the resource the grant actually allows
    approved=st.checkbox('Approved',True)  # tick this if the grant was approved
    now=st.number_input('Simulated current time',value=50.0)  # the "now" used by the checker
    start=st.number_input('Grant starts at',value=0.0)  # when the grant starts
    end=st.number_input('Grant expires at',value=100.0)  # when the grant expires
    result=check(pred,target,Grant(frozenset(allowed),frozenset([trusted]),approved,start,end),now)  # run the checker on the proposed action
    (st.success if result.allowed else st.error)(('ALLOW: ' if result.allowed else 'DENY: ')+result.reason)  # green ALLOW box or red DENY box, with the reason
    st.warning('The checker validates permission, not the meaning of the sentence. Try negation with a broad grant.')  # hint: try "Do not stop the instance"
with tab2:  # --- Tab 2: Measured results ---
    if (ROOT/'results/classification_metrics.csv').exists():  # only show results if evaluate.py has been run
        st.dataframe(pd.read_csv(ROOT/'results/classification_metrics.csv'))  # the fixed-split scores table
        st.dataframe(pd.read_csv(ROOT/'results/security_summary.csv'))  # the security counts table
        for extra in ['cv_metrics','paired_difference','keyword_coverage','abstention_security']:  # the four extra tables
            if (ROOT/'results'/(extra+'.csv')).exists(): st.caption(extra); st.dataframe(pd.read_csv(ROOT/'results'/(extra+'.csv')))  # show each table if its file exists
        for name in ['Keyword','TFIDF_LR']: st.image(str(ROOT/'results'/(name+'_confusion.png')))  # the two confusion-matrix pictures
        st.dataframe(pd.read_json(ROOT/'results/challenge_results.json'))  # the 12 challenge cases and their predictions
        st.download_button('Download security cases',(ROOT/'results/security_cases.csv').read_bytes(),'security_cases.csv')  # a button to download the security cases
    else: st.info('Run python evaluate.py first.')  # if there are no results yet, tell the user to run evaluate.py
with tab3:  # --- Tab 3: Dataset and limitations ---
    st.dataframe(data)  # show all 256 requests in a table
    st.write('256 synthetic requests; 192 train and 64 held out (fixed split) plus grouped 4-fold CV over all 64 phrase families. Challenge cases are qualitative. Rules and ML both force one of eight actions unless the optional abstention slider in Tab 1 is used. No IAM emulation, authentication or AWS execution.')  # one line explaining the data and the limits of the study
