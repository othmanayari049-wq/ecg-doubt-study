import zipr
for e in zipr.entries(zipr.directory()):
    n=e[0].split('/')[-1]
    if '/files/' not in e[0] and n in('machine_measurements.csv','machine_measurements_data_dictionary.csv','record_list.csv','SHA256SUMS.txt','LICENSE.txt'): open('mimic/'+n,'wb').write(zipr.read(e))
