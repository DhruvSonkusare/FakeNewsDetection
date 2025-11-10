import tensorflow as tf
from tensorflow.saved_model import load

model=load("fake_news_model") # Loading neural network

#Input news text for prediction
texts=['''BUENOS AIRES (Reuters) - Argentina s defense ministry said seven failed  satellite calls "
" that it believes came from a missing naval submarine were detected on Saturday in a likely sign the crew of 
       44 was trying to reestablish contact. The calls, believed to be from the ARA San Juan submarine, 
       lasted between four and 36 seconds in the late morning and early afternoon, the ministry said in an emailed statement. 
       The ministry said it was working on tracing the location with an unnamed U.S. company specialized in satellite communications.''','''
World
Israel declares Gaza City a combat zone, says bodies of 2 hostages recovered as it expands the war
By Duarte Dias
Updated on: August 29, 2025 / 9:34 AM EDT / CBS News

Israel's military said Friday that it had launched the "initial stages" of a planned offensive to seize Gaza City, declaring the Palestinian territory's biggest population center a "dangerous combat zone." The Israel Defense Forces said it was suspending daily "humanitarian pauses" in the fighting in Gaza City, which have allowed food and other aid materials to be brought in during the daylight hours.

As Israel pressed ahead with its planned expansion of the war against Hamas, Prime Minister Benjamin Netanyahu said in a statement that the body of Ilan Weiss — among the 251 people taken hostage during the Hamas-led, Oct. 7, 2023, terrorist attack that sparked the war in Gaza — had been recovered from the enclave.

Netanyahu said the body of a second hostage had also been returned to Israel and was being identified by forensic teams.

Israeli officials, including Netanyahu, had made their plans to push into Gaza City clear for weeks. The expansion of the war, which was announced along with an expanded call-up of 60,000 Israeli military reservists, drew international condemnation from the moment it was announced.''',
'''Washington — President Trump has revoked former Vice President Kamala Harris' U.S. Secret Service protection, a senior White House official confirmed to CBS News.

Former vice presidents, their spouses and children younger than 16 typically only continue to receive protection by the Secret Service for up to six months after leaving office under a law passed by Congress in 2008. But for recent administrations, an outgoing vice president's detail has been extended beyond that allotted time because of a heightened threat environment.

Federal law allows the secretary of Homeland Security to direct the Secret Service to provide temporary protection for a former vice president for longer than six months after leaving the White House "if the Secretary of Homeland Security or designee determines that information or conditions warrant such protection."

Former President Joe Biden had signed an executive order in early January that extended Harris' detail to 18 months after she left office, two senior officials at the Department of Homeland Security told CBS News.

But Mr. Trump made the decision Thursday to revoke that continued protection, and an executive memorandum was issued to Homeland Security Secretary Kristi Noem directing her to rescind Harris' Secret Service detail, effective Sept. 1, the officials said.

The directive was then forwarded to the Secret Service, and the agency will comply with the order, the Homeland Security officials said.

The U.S. Secret Service ran a threat assessment on Harris and did not find anything alarming, nothing that would warrant extending her detail past the usual six months, according to sources familiar with the situation. 

"The Vice President is grateful to the United States Secret Service for their professionalism, dedication, and unwavering commitment to safety," Kirsten Allen, a senior adviser to Harris, said in a statement to CBS News.

The decision by Mr. Trump was first reported by CNN.

Since returning to the White House for a second term, Mr. Trump's administration has removed Secret Service protection for several people, including John Bolton, who was the president's national security adviser in his first term, and Hunter Biden and Ashley Biden, the children of former President Joe Biden.

Former presidents and their spouses receive Secret Service protection for life, but that ends for a president's children who are over the age of 16 when they leave the White House. Biden, however, had signed an executive order before the end of his term that extended protection for his adult children, multiple sources told CBS News in March.''']


# Tensorflow bht saare provision la rha hai future me isliye signatues ek property create kiya hai jisse alg alg provisions hum use kr paye
predict=model.signatures['serving_default'] #signature ke pass se predict function hota hai
 

tensor=tf.constant(texts) # constant function changes any type of datatype to tensor  

output=predict(tensor)

# print(output)

array=output['output_0'].numpy()
print(array)


predicted_value=array[0][0]
print(predicted_value)

if predicted_value<=0.5:
    print("Fake News")
else:
    print("True News")


#Multiple news predict krne ke liye loop create kiya hai
for t in array:
    for prediction in t:
        if prediction<=0.5:
            print("Fake News")
        else:
            print("True News")




