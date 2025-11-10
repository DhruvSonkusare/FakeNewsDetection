import pandas as pd
from keras.layers import TextVectorization,Embedding,Dense,LSTM
from keras.models import Sequential

#Loading train file 
df=pd.read_csv("fake_news_dataset/train (2).csv",delimiter=";",index_col=0)
print(df.head())

#Trained Input
train_x=df['text']

#Trained Output
train_y=df['label']

#Creating object if TextVectorization which converts raw TEXT data into INTEGER  which is used as input for neural network 
vectorizer=TextVectorization(output_sequence_length=10) # output_sequence_length controls final length of tokenized sequence of each input string (Padding)

#Creating Vocabulary
vectorizer.adapt(train_x.values)

#Getting vocabulary
vocabulary=vectorizer.get_vocabulary()

print(vocabulary[0:10])



#Neural Network
model=Sequential([
    vectorizer, #Input Layer - Object vectorizer
    Embedding(input_dim=len(vocabulary),output_dim=5),  
    LSTM(16),
    
    
    Dense(1,activation="sigmoid")


])
model.summary()


model.compile(loss="binary_crossentropy",metrics=['accuracy'])
model.fit(train_x.values,train_y.values,batch_size=32,epochs=2)
model.export("fake_news_model_LSTM_model")
df_test=pd.read_csv("fake_news_dataset/test (1).csv",delimiter=";",index_col=0)

test_x=df_test['text']
test_y=df_test['label']


loss,accuracy=model.evaluate(test_x.values,test_y.values)
print("Loss=",loss)

print("Accuracy=",accuracy)












