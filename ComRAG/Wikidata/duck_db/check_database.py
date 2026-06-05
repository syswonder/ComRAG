from openai import OpenAI
import httpx
import os

proxy_url = os.getenv("OPENAI_PROXY", "")
client_kwargs = {
    "base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    "api_key": os.getenv("OPENAI_API_KEY", ""),
}
if proxy_url:
    client_kwargs["http_client"] = httpx.Client(proxy=proxy_url)

client = OpenAI(**client_kwargs)

prompt = '''
Given a question, some clues, the associated retrieved knowledge triplets and related contexts, you are asked to evaluate if these resources, combined with your pre-existing knowledge, are sufficient to formulate a answer ({{Yes}} or {{No}}).
Your answer must begin with {{Yes}} or {{No}}.
# If you answered {{Yes}}, you must list ALL answer entities mentioned in the knowledge. The analyzed answer entities must be enclosed in curly brackets {{...}} as a comma-separated list. Do not provide partial answers. Missing any valid answer entity will be considered incorrect.
# If you answered {{No}}, indicating you are not sure, please respond with NOT ENOUGH INFO, and if applicable, please summarize any insights so far that may be helpful for varify the claim, which must also be enclosed in curly brackets {{xxxxxx}}

Here are some examples:
### Example 1:
Question:
The Sentinelese language is the language of people of one of which Islands in the Bay of Bengal ?
(Clues):
None
(Knowledge triplets):
Sentinelese language, indigenous to, Sentinelese people
(Triplet's related context):
The Sentinelese, also known as the Sentineli and the North Sentinel Islanders, are an indigenous people who inhabit North Sentinel Island in the Bay of Bengal in the northeastern Indian Ocean.
(Knowledge triplets):
Bay of Bengal, area, Andaman and Nicobar Islands
(Triplet's related context):
Andaman and Nicobar Islands are an archipelagic island chain in the eastern Indian Ocean across the Bay of Bengal, they are part of India.They are within the union territory of the Andaman and Nicobar Islands
### Answer:
{{Yes}} The analyzed answer entity is {{Andaman and Nicobar Islands}}.

### Example 2:
Question:
Who is the coach of the team owned by the most famous English former professional footballer?
(Clues):
The most famous English former professional footballer is David Beckham.
(Knowledge triplets):
David Beckham, co-owned, Inter Miami CF
(Triplet's related context):
Inter Miami CF, founded in 2018, is a professional soccer club based in Miami, Florida. It competes in Major League Soccer (MLS) as part of the Eastern Conference. David Beckham made a 3 years contract with his major coach.
### Answer:
{{No}} The Given knowledges provide helpful information that the footballer is David Beckham and David Beckham's ownership of Inter Miami CF, but they do not explicitly mention who the coach is. The useful information for now is {{the team owned by the famous English former professional footballer David Beckham is Inter Miami CF}}

Now, please carefully consider the following case and remember to provide your answer in the format mentioned above:
If you answered {{Yes}}, you must list ALL answer entities mentioned in the knowledge. The analyzed answer entities must be enclosed in curly brackets {{...}} as a comma-separated list. Do not provide partial answers. Missing any valid answer entity will be considered incorrect.
If you answered {{No}}, indicating you are not sure, please respond with NOT ENOUGH INFO, and if applicable, please summarize any insights so far that may be helpful for varify the claim, which must also be enclosed in curly brackets {{xxxxxx}}

### Question:Who starred in Bodyguard?
(Clues):Question: Which 2011 Indian romantic comedy film features both Raj Babbar and Mahesh Manjrekar? Answer: Bodyguard
# References
My Bodyguard

My Bodyguard is a 1980 American comedy-drama film directed by Tony Bill (his directorial debut), and written by Alan Ormsby. The film stars Chris Makepeace, Adam Baldwin, Matt Dillon, Martin Mull, and Ruth Gordon. The film was the debut of both Baldwin and an uncredited Jennifer Beals, and was Joan Cusack's first major film. Clifford Peache (Chris Makepeace) lives in an upscale Chicago luxury hotel with his father (Martin Mull), who manages the hotel, and his eccentric but loving grandmother (Ruth Gordon). Clifford spends his nights with his family relaxing on the rooftop patio and spying on the neighbors through a telescope.
Bodyguard (2011 Hindi film)

Bodyguard is a 2011 Indian action romantic comedy film co written and directed by Siddique. It is a remake of the director's own 2010 Malayalam film of the same name starring Dileep and Nayantara. The film was produced by Atul Agnihotri and Alvira Khan Agnihotri it featured Salman Khan and Kareena Kapoor in the lead roles, with Aditya Pancholi in a special appearance and Karisma Kapoor in a voice role. It also stars Raj Babbar, Mahesh Manjrekar and Hazel Keech in supporting roles. The film's first look and theatrical trailer was unveiled on 21 July 2011.
The film was produced by Atul Agnihotri and Alvira Khan Agnihotri it featured Salman Khan and Kareena Kapoor in the lead roles, with Aditya Pancholi in a special appearance and Karisma Kapoor in a voice role. It also stars Raj Babbar, Mahesh Manjrekar and Hazel Keech in supporting roles. The film's first look and theatrical trailer was unveiled on 21 July 2011. "Bodyguard" was released in 3250 theatres worldwide. The film broke many records upon its release.
It also stars Raj Babbar, Mahesh Manjrekar and Hazel Keech in supporting roles. The film's first look and theatrical trailer was unveiled on 21 July 2011. "Bodyguard" was released in 3250 theatres worldwide. The film broke many records upon its release. Within the first day of its release, it went on to become the highest opening day grosser as well as the biggest grosser ever for a single day up until then.
The Bodyguard (2004 film)

The Bodyguard (Thai: บอดี้การ์ดหน้าเหลี่ยม) is a 2004 wire fu action-comedy written and directed by Thai comedian and actor Petchtai Wongkamlao and featuring martial-arts choreography by Panna Ritikrai. It is followed by the 2007 sequel, "The Bodyguard 2". After a shootout with dozens of assassins, Wong Kom, bodyguard to Chot Petchpantakarn, the wealthiest man in Asia, finds his subject killed. Chaichol, the son and heir to the family fortune, fires the bodyguard and takes it upon himself to find the killers. He's then ambushed, and the rest of the bodyguard team is wiped out.
It was released in China on July 15, 2016. "The bodyguard" is a mixture of action-packed Kung Fu film and drama. Wu-Lin, the protagonist chose the dark path to seek for revenge, and take the law in his own hands. Wu-Lin is not just a regular man from the rural village, he is also the Successor of an ancient, once powerful Chinese clan, the "Iron Feet". After the death of the clan master, Wu-Lin left the village and come to the City of Stone-cold to look for his fellow apprentice Jiang Li.
Clifford initially fights incompetently, but becomes angry and finally lands a solid punch which knocks Moody down and breaks his nose. Moody sits on the ground, whining. Ricky retrieves his motorcycle and as they leave together, he jokingly asks Clifford to be "his" bodyguard. "My Bodyguard" opened on July 11, 1980, in limited release, and wide release on August 15, 1980. In its limited weekend, the film opened at #3 with 178,641andwentontogross 22,482,953 in the United States.
As Clifford, Ricky, and a few friends from school, including fellow bully-magnets Carson (Paul Quandt), Shelley (Joan Cusack), and an unnamed girl (Jennifer Beals), eat lunch in Lincoln Park, Moody and his gang approach. Moody has enlisted the help of an older bodybuilder named Mike (Hank Salas), someone he announces is "his" bodyguard. Mike intimidates and physically abuses the younger Ricky, and vandalizes his motorcycle before Moody pushes it into the lagoon. Ricky runs away. He later comes to Clifford to ask for money, ostensibly to pay for pulling the motorcycle out of the lagoon.
It is followed by the 2007 sequel, "The Bodyguard 2". After a shootout with dozens of assassins, Wong Kom, bodyguard to Chot Petchpantakarn, the wealthiest man in Asia, finds his subject killed. Chaichol, the son and heir to the family fortune, fires the bodyguard and takes it upon himself to find the killers. He's then ambushed, and the rest of the bodyguard team is wiped out. Chaichol, however, comes out of it alive, and finds himself in a Bangkok slum, living with a volunteer car-accident rescue squad and falling in love with tomboyish Pok.
A prequel to his 2004 film, "The Bodyguard", "The Bodyguard 2" tells the origins of Petchtai's bodyguard character, and like the first film, it features a host of cameo appearances by Thai celebrities, including action star Tony Jaa. With a budget of over 100,000,000 baht, the film was the most expensive in Thai cinema before "Ong Bak 2" surpassed it in late 2008. Khamlao is a secret agent for the country of Wongnaileum, which shares the common Isan dialect and culture with its neighboring country, Thailand (similar to [Laos]). He is dispatched to Bangkok on a secret mission to track down some terrorists. To do so, he goes undercover as a luk thung singer working for a record label that serves as a front company for dealers in weapons of mass destruction.
'''

completion = client.chat.completions.create(
    model="gpt-3.5-turbo-16k",
    messages=[
        {"role": "user", "content": prompt}
    ]
)

print(completion.choices[0].message.content)
