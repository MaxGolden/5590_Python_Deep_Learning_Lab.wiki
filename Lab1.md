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


### Lab1 - 6. Program a code which download a web page contains a table using Request library, then parse <br> the page using Beautiful soup library. You should save the information about the `states` and their `capitals` in a file.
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

### Lab1 - 1. Write a program that computes the net amount of a bank account based a transaction log from console input. The transaction log format is shown as following:<br> Suppose the following input is supplied to the program:<br>


> Deposit 300<br> 
> Deposit 250 <br> 
> Withdraw 100 <br> 
> Deposit 50 <br><br> 
> Then the output should be <br> 
> Total amount -$500

* The first thing I did was parse the string into two words 
```python
    new_log = input("enter Deposit or Withdraw followed by the amount: ")
    log_split =  new_log.split(" ")
```

* Next I execuded deposit or withdraw based on the first index of the new log_split list
```python
    if log_split[0].lower()== "deposit":
        try:
            current += int(log_split[1])
        except:
            print ("invalid input")

    elif log_split[0].lower()== "withdraw":
        try:
            current -= int(log_split[1])
        except:
            print ("invalid input")
```
* Then finally I print the balance to the user <br>
![1](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab1/Josiah_screenshots/lab1_1.jpg)

* Output of lab 1 - 1 <br>
![2](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab1/Josiah_screenshots/Lab1_1_re.jpg)


### Lab1 - 2. Suppose you have a list of tuples as follows:<br>

> [( ‘John’, (‘Physics’, 80)) , (‘ Daniel’, (‘Science’, 90)), (‘John’, (‘Science’, 95)), (‘Mark’,(‘Maths’, 100)), (‘Daniel’, (’History’, 75)), (‘Mark’, (‘Social’, 95))] <br>

### Create a dictionary with keys as names and values as list of (subjects, marks) in sorted order.
> {<br>
>    John : [(‘Physics’, 80), (‘Science’, 95)]<br>
>    Daniel : [ (’History’, 75), (‘Science’, 90)]<br>
>    Mark : [ (‘Maths’, 100), (‘Social’, 95)]<br>
> }<br>


* Approach: If the name of the student was not a key in the dictionary, I created a new student with and empty list. I then appended to that lost the tuple. If the name is already in the list then I simply added the class and grade to that key. 
```python
student_dict = {}

for student in student_list:
    if student[0] not in student_dict:
        student_dict[student[0]] = list()
        student_dict[student[0]].append(student[1])
    else:
        student_dict[student[0]].append(student[1])

for student in student_dict :
    print (student,":", student_dict[student])
```
* The last thing I did was to print out the dictionary to demonstrate that it worked: <br>
![3](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab1/Josiah_screenshots/lab1_2.jpg)

### Lab1 - 5. Write a python program to create any one of the following management systems. <br>1. Airline Booking Reservation System (e.g. classes Flight, Person, Employee, Passenger etc.)<br>2. Library Management System(eg: Student, Book, Faculty, Department etc.)
### Prerequisites: 
> a. Your code should have at least five classes <br>
> b.Your code should have _init_ constructor in all the classes<br>
> c. Your code should show inheritance at least once<br>
> d. Your code should have one super call<br>
> e. Use of self is required<br>
> f. Use at least one private data member in your code<br>
> g. Use multiple Inheritance at least once<br>
> h. Create instances of all classes and show the relationship between them<br>
> Comment your code appropriately to point out where all these things are present<br>

* My first task was to create the classes that would be required
```python
# Class 1
class Department(object):
    def __init__(self, name: str): # INIT Constructor
        self.name = name


# Class 2
class Book(object):
    # used for auto creating unique ids when book is created
    __numBooks =0   # private variable

    def __init__(self, name: str, dep: Department): # INIT Constructor
        self.name = name
        self.department = dep
        self.id = Book.__numBooks + 1
        Book.__numBooks += 1
        # keeps track of which student or staff has book checked
        self.owner = 0
```
* Person class and child classes: <br> In the Person class I created the functions that would handle checking a book out and in.
```python
# Class 3
class Person(object):
    __num_persons = 0

    def __init__(self, first, last): # INIT Constructor
        self.first_name = first
        self.last_name = last
        self.book_list = []
        self.id = Person.__num_persons + 1
        Person.__num_persons += 1

    def change_info(self, first, last):
        self.first_name = first
        self.last_name = last

    def check_out_book(self, book: Book):
        if book.owner == 0:
            self.book_list.append(book)
            book.owner = self.id
        else:
            print("Book already checked out")

    def return_book(self, book: Book):
        if book in self.book_list:
            index = self.book_list.index(book)
            self.book_list.pop(index)
            book.owner = 0


# Class 4
class Student(Person):

    def __init__(self, first, last): # INIT Constructor
        super(Student, self).__init__(first, last)  # Inheritance Super call



# Class 5
class Faculty(Person):

    def __init__(self, dep: Department, first, last):  # INIT Constructor
        super(Faculty, self).__init__(first, last)  # Inheritance Super Call
        self.department = dep
```
* This system keeps the books checked out as a element of the person.book_list who has them, and it keeps track in the book the id of the person who has it.<br>In this way, the system can either look through books to see who has them, or look through people to see who has which books. <br>The system prevents a ‘double checkout’ by ascribing the id of the person who has a book to book.owner. The only way to check out a book is that the book.own is 0 
* This prevents double checkouts:

```python
    def check_out_book(self, book: Book):
        if book.owner == 0:
            self.book_list.append(book)
            book.owner = self.id
        else:
            print("Book already checked out")

    def return_book(self, book: Book):
        if book in self.book_list:
            index = self.book_list.index(book)
            self.book_list.pop(index)
            book.owner = 0
```
* Test Output: <br> Inorder to test, I created multiple instances of the classes that were used for testing
```python
# create departments
English = Department("English")
Spanish = Department("Spanish")

# create books
book_1 = Book("1st Grade Spelling", English)
book_2 = Book("Learn Spanish!", Spanish)
book_3 = Book("Conversational Spanish", Spanish)
book_4 = Book("Shakespeare", English)
# creates library
library=[book_1,book_2,book_3,book_4]

# Create Students
Student_1 = Student("Billy", "Ray")
Student_2 = Student("Sally", "Sue")
Student_3 = Student("Sarah", "Conely")
# creates class list
Students = [Student_1, Student_2, Student_3]

# Create Faculty
faculty_1 = Faculty(English, "Kim", "Kardashian")
faculty_2 = Faculty(Spanish, "Bob", "Cortez")
# creates Faculty list
Staff = [faculty_1, faculty_2]
```
* The result was that the objects were created correctly: <br>
![4](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab1/Josiah_screenshots/lab1_5_1.jpg)
* Then, I used the classes to check out some books and see the behavior:
```python
faculty_2.check_out_book(book_1)
Student_1.check_out_book(book_1)
Student_1.check_out_book(book_2)
Student_1.check_out_book(book_3)
```
* Notice that faculty_2 and Student_1 are both trying to check out book_1. This should prevent student 1 from obtaining the book since the faculty already has it. <br>Notice that we get a log of an error “book already checked out” 

![3](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab1/Josiah_screenshots/lab1_5_3.jpg)
#### We then see that student_1 was succecessful in getting book 2 and 3 and that Faculty 1 was able to get book_1. 

* Then I tested the return functionality: 
```python
Student_1.return_book(book_2)
```
* After running this code could see that the book was successfully returned <br>
![5](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab1/Josiah_screenshots/lab1_5_4.jpg)
#### Student 1 no longer had book_2 but still had book_3


### References
* 1. https://github.com/saria85/PythonProgramming-summer2017
* 2. https://beautiful-soup-4.readthedocs.io/en/latest/
* 3. http://www.w3resource.com/pythonexercises/https://www.slideshare.net/milkers/beautiful-soup?qid=64c9989d-94f7-4811-b3102cd7cfcb272e&v=&b=&from_search=6
* 4. https://www.learnpython.org/

### Thank you
---
`Edited by Josiah Conely & Hongkun Jin (Max)`