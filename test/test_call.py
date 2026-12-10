class Person:
    def __call__(self, name):
        print("调用__call__方法," + "Hello," + name)

    def hello(self, name):
        print("Hello," + name)


person = Person()
person("Li Ming")
person.hello("Li Ming")
