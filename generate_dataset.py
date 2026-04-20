import random
import csv

# Extended sponsor lines
sponsors = [
    'this video is sponsored by nordvpn',
    'brought to you by skillshare',
    'this episode is sponsored by audible',
    'thanks to expressvpn',
    'bluehost makes hosting easy',
    'better help mental health',
    'raycon premium audio',
    'brought to you by grammarly',
    'manscaped grooming',
    'brilliant org problem solving',
    'seatgeek ticket platform',
    'warby parker glasses',
    'factor healthy meals',
    'fabfitfun subscription',
    'ridge wallet slim',
    'freshbooks invoicing software',
    'keeps hair loss treatment',
    'liquid iv hydration',
    'established titles land',
    'tribut backup solution',
    'squarespace website builder',
    'upstart personal loans',
    'honey coupon finder',
    'dashlane password manager',
    'lastpass secure passwords',
    '1password all passwords',
    'bitwarden open source',
    'surfshark affordable vpn',
    'mullvad privacy vpn',
    'proton secure vpn',
]

# Extended intro lines
intros = [
    'welcome back to the channel guys',
    'hey whats up everybody',
    'yo what is good',
    'hello everyone welcome back',
    'what is up my friends',
    'hey everyone welcome to the channel',
    'welcome back another episode',
    'yo everyone what is up',
    'hey what is up welcome',
    'welcome to the stream everyone',
    'hey how is everyone doing',
    'yo yo what is happening',
    'hello hello everyone',
    'what is going on everyone',
    'yo what is good',
    'hey thanks for tuning in',
    'welcome to the community',
    'welcome back family',
    'yo welcome back',
    'hey glad you are here',
]

# Extended content lines
content = [
    'today we will learn javascript',
    'lets dive into the details',
    'in this video we build something',
    'let me show you how',
    'we explore this concept',
    'heres everything you need to know',
    'let me break this down',
    'the key point is important',
    'here is what you understand',
    'pay close attention to this',
    'now this is where it gets interesting',
    'the secret is actually simple',
    'this is hands down the best way',
    'the reason this works is genius',
    'this is absolutely crucial',
    'you will not believe this part',
    'listen this will change things',
    'the truth is straightforward',
    'this is legitimately game changing',
    'everyone should know this',
]

# Extended outro lines
outro = [
    'thanks for watching see you next time',
    'thanks so much for watching',
    'do not forget to like and subscribe',
    'smash that like button',
    'subscribe for more content',
    'turn on notifications',
    'see you in the next one',
    'catch you later',
    'peace out',
    'goodbye everyone',
    'thanks for sticking around',
    'appreciate the support',
    'drop a like if you enjoyed',
    'comment your thoughts',
    'thanks for everything',
    'have a great day',
    'until next time',
    'talk to you soon',
    'bye everyone',
    'see you later',
]

print('Generating 10000 lines dataset...')

# Generate 10000 lines maintaining distribution
all_lines = []

# Add 2500 sponsor lines (25%)
for i in range(2500):
    line = random.choice(sponsors)
    all_lines.append((line, 'sponsor'))

# Add 2500 intro lines (25%)
for i in range(2500):
    line = random.choice(intros)
    all_lines.append((line, 'intro'))

# Add 4000 content lines (40%)
for i in range(4000):
    line = random.choice(content)
    all_lines.append((line, 'content'))

# Add 1000 outro lines (10%)
for i in range(1000):
    line = random.choice(outro)
    all_lines.append((line, 'outro'))

# Shuffle to mix categories
random.shuffle(all_lines)

# Write to CSV
with open('ml-model/dataset/dataset.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['text', 'label'])
    writer.writerows(all_lines)

print('✅ Generated 10000 lines successfully!')
print('Distribution:')
print('  - Sponsor: 2500 (25%)')
print('  - Intro: 2500 (25%)')
print('  - Content: 4000 (40%)')
print('  - Outro: 1000 (10%)')
print('📄 File: ml-model/dataset/dataset.csv')
