# Welcome to Josiah Conely & Hongkun Jin LAB1 Wiki page

Hongkun Jin / ClassID: 20 / TeamID: unknown <br>
Josiah Conely / ClassID: 09 / TeamID: unknown 

---
## Lab1 - The following assignment focus on to make one familiar with python basic topics

* Code Link: <br>
[Lab1_Hongkun_Code](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/tree/master/Lab1) <br>
[Lab1_Josiah_Code](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/tree/lab-5) <br>

* YouTube Link: [LAB1_Video](https://youtu.be/vz-jhgpinnE)


## Section 1. Lab1 - 3, 4, 6 (Hongkun Jin - 14)

### Lab1 - 3. Consider the following scenario. You have a list of students who are attending class "Python"<br> and another list of students who are attending class "Web Application".
> Find the list of students who are attending both the classes. <br>
> Also find the list of students who are not common in both the classes.

### Print the both lists. Consider accepting the input from the console for list of students that belong to <br> class “Python” and class “Web Application”.
<br>

* I created the student lists for the class `Python` and `Web Application`, as below:

```python
class_python = ["Max", "brand", "Jack", "Lily", "Gigi"]
class_webApp = ["Max", "Kailey", "Gigi", "Fill", "Amy"]
```
* Then I used `set` basic math method to get students who are attending both the classes and who are not <br> common in both the classes.

```python
both_class = set(class_python) & set(class_webApp)
diff_class = set(class_python) ^ set(class_webApp)
```

* Then, print the results
```python
print('Students who are attending both the classes \n', both_class, '\n')
print('Students who are not common in both the classes \n', diff_class)
```
* And the results like this:
```
J:\Python3.6.4\python.exe J:/5590Dl/Lab1/Source/lab1_3.py
Students who are attending both the classes 
 {'Max', 'Gigi'} 

Students who are not common in both the classes 
 {'Amy', 'Kailey', 'Lily', 'Fill', 'brand', 'Jack'}

Process finished with exit code 0
```
* The output screenshot:
![1](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab1/Hongkun_Jin_Lab1/Documentation/lab1_3.png)


### Lab1 - 4. Given a string, find the longest substring without repeating characters along with the length.
> Input: "pwwkew" <br>
> output: wke, 3
<br>
* Input string and length of string:

```python
chars = "pwwkew"
len_chars = len(chars)
```

* We used the first `for` loop to find the longest substring length without repeating characters
```python
longest = 0
for i in range(len_chars):
    seen = set()
    for j in range(i, len_chars):
        if chars[j] in seen:
            all_words = ''.join(str(s) for s in seen)
            break
        seen.add(chars[j])
    longest = max(len(seen), longest)
```
* And I used the second `for` loop to find the longest substring and saved each char as a list, as below:

```python
for i in range(len_chars):
    seen = set()
    for j in range(i, len_chars):
        if chars[j] in seen:
            if len(seen) == longest:
                first_1 = j
                break
            break
        seen.add(chars[j])
print(first_1, longest)
```
* Finally, transfer the list to a string as the question required `wke`:

```python
ksee = ""
for i in range(first_1-longest, first_1):
    ksee = ksee + chars[i]
print('Output: ', ksee, ',', longest)
```

* This is the final result:
```
J:\Python3.6.4\python.exe J:/5590Dl/Lab1/Source/lab1_4.py
Input: pwwkew
Output:  wke , 3

Process finished with exit code 0
```
![1](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab1/Hongkun_Jin_Lab1/Documentation/lab1_4.png)


### Lab1 - 6. Program a code which download a web page contains a table using Request library, then parse <br> the page using Beautiful soup library. You should save the information about the `states` and their <br> `capitals` in a file.
> Sample input: https://en.wikipedia.org/wiki/List_of_states_and_territories_of_the_United_States <br>
> Sample output: Save the table in this link into a file


* I uesd the `urllib.request` and `BeautifulSoup` to request the url:<br>`https://en.wikipedia.org/wiki/List_of_states_and_territories_of_the_United_States` :
```python
url = "https://en.wikipedia.org/wiki/List_of_states_and_territories_of_the_United_States"
    source_code = urllib.request.urlopen(url)
    plain_text = source_code
    soup = BeautifulSoup(plain_text, "html.parser")
```

* Then start to find the table and parse the content(`states` and `capitals`) to a file, we use `.csv. as output<br> file. the code is as below:

```python
    table_states = soup.find('table', {'class': "wikitable sortable plainrowheaders"})

    # Top title of the table
    caption_1 = table_states.find('caption').getText()
    with open('csv_states.csv', 'a') as csvFile:
        csvFile.write(caption_1)
        csvFile.close()

    # The original Wiki page has the "thead" for showing the title of the table, but the text parsed by BeautifulSoup
    # did not has the "thead" . I will created the title by myself
    title_table = ["Name", "postal abbreviation", "Capitals", "Largest City", "Established", "Population",
                   "Total Area(m2)", "Total Area(km2)", "Land Area(m2)", "Land Area(km2)", "Water Area(m2)",
                   "Water Area(km2)", "Number of Reps."]
    with open('csv_states.csv', 'a') as csvFile:
        writer = csv.writer(csvFile)
        writer.writerow(title_table)
        csvFile.close()

    table_tbody = table_states.find('tbody')
    tbody_tr = table_tbody.find_all('tr')
    all_1 = []
    for tr in tbody_tr:
        row_all = []
        th_tr = tr.find_all('th')
        for th in th_tr:
            a_th = th.find_all('a')
            for a in a_th:
                if a.get('title'):
                    row_all.append(a.get('title'))

        td_tr = tr.find_all('td')
        for td in td_tr:
            if td.get('colspan') == '2':
                row_all.append(td.getText())
            row_all.append(td.getText())

        all_1.append(row_all)

        with open('csv_states.csv', 'a') as csvFile:
            writer = csv.writer(csvFile)
            writer.writerow(row_all)
```

* The original Wiki page has the "thead" for showing the title of the table, but the text parsed by BeautifulSoup did not <br>has the "thead". I created the table title by myself

* The output screenshot:

![1](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab1/Hongkun_Jin_Lab1/Documentation/lab1_6.png)


## Section 2. Lab1 - 1, 2, 5 (Josiah Conely)

### Lab1 - 1. 

* doc


### Lab1 - 2. 


* doc

### Lab1 - 5.

* doc
### References
* 1. https://github.com/saria85/PythonProgramming-summer2017
* 2. https://beautiful-soup-4.readthedocs.io/en/latest/
* 3. http://www.w3resource.com/pythonexercises/https://www.slideshare.net/milkers/beautiful-soup?qid=64c9989d-94f7-4811-b3102cd7cfcb272e&v=&b=&from_search=6
* 4. https://www.learnpython.org/

### Thank you
---
`Edited by Josiah Conely & Hongkun Jin (Max)`