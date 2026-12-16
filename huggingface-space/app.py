"""
Infinite Context - Hugging Face Spaces Demo

Searches a Python re-implementation of HAT (Hierarchical Attention Tree) over one of
two generated collections and shows the passages it retrieves. No model writes an
answer. The Rust package in the repository is not used here.

Deploy to: https://huggingface.co/spaces
"""

import gradio as gr
import numpy as np
import time
import random
from sentence_transformers import SentenceTransformer

# =============================================================================
# HAT Index Implementation (Pure Python for HF Spaces)
# =============================================================================

class HATIndex:
    """Hierarchical Attention Tree - Python implementation."""

    def __init__(self, dims: int, beam_width: int = 10):
        self.dims = dims
        self.beam_width = beam_width
        self.sessions = []
        self.current_session = None
        self.current_doc = None
        self.total_chunks = 0

    def new_session(self):
        session = {
            'id': len(self.sessions),
            'centroid': np.zeros(self.dims),
            'documents': [],
            'count': 0,
            'name': '',
        }
        self.sessions.append(session)
        self.current_session = session
        self.current_doc = None

    def new_document(self, name=''):
        if self.current_session is None:
            self.new_session()
        doc = {
            'id': len(self.current_session['documents']),
            'centroid': np.zeros(self.dims),
            'chunks': [],
            'count': 0,
            'name': name,
        }
        self.current_session['documents'].append(doc)
        self.current_doc = doc

    def add(self, embedding: np.ndarray, text: str, metadata: dict = None):
        if self.current_doc is None:
            self.new_document()

        chunk = {
            'id': self.total_chunks,
            'embedding': embedding,
            'text': text,
            'metadata': metadata or {},
        }
        self.current_doc['chunks'].append(chunk)
        self.total_chunks += 1

        # Update centroids
        self._update_centroid(self.current_doc, embedding)
        self._update_centroid(self.current_session, embedding)

    def _update_centroid(self, container, embedding):
        container['count'] += 1
        n = container['count']
        container['centroid'] = (container['centroid'] * (n - 1) + embedding) / n

    def search(self, query_embedding: np.ndarray, k: int = 10):
        if not self.sessions:
            return []

        # Level 1: Score sessions
        session_scores = []
        for session in self.sessions:
            if session['documents']:
                sim = self._cosine_sim(query_embedding, session['centroid'])
                session_scores.append((session, sim))

        session_scores.sort(key=lambda x: x[1], reverse=True)
        top_sessions = session_scores[:self.beam_width]

        # Level 2: Score documents
        doc_scores = []
        for session, _ in top_sessions:
            for doc in session['documents']:
                if doc['chunks']:
                    sim = self._cosine_sim(query_embedding, doc['centroid'])
                    doc_scores.append((doc, sim, session))

        doc_scores.sort(key=lambda x: x[1], reverse=True)
        top_docs = doc_scores[:self.beam_width]

        # Level 3: Score chunks
        chunk_scores = []
        for doc, _, session in top_docs:
            for chunk in doc['chunks']:
                sim = self._cosine_sim(query_embedding, chunk['embedding'])
                chunk_scores.append({
                    'text': chunk['text'],
                    'score': float(sim),
                    'session_name': session.get('name', f"Session {session['id']}"),
                    'doc_name': doc.get('name', f"Doc {doc['id']}"),
                    'metadata': chunk['metadata'],
                })

        chunk_scores.sort(key=lambda x: x['score'], reverse=True)
        return chunk_scores[:k]

    def _cosine_sim(self, a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)

    def stats(self):
        return {
            'sessions': len(self.sessions),
            'documents': sum(len(s['documents']) for s in self.sessions),
            'chunks': self.total_chunks,
            'tokens_est': self.total_chunks * 30,
        }


# =============================================================================
# Topic paragraphs: short paragraphs about 22 technical topics (545 paragraphs).
# Each topic links to its Wikipedia article for further reading. The paragraphs
# were written for this demo and mostly do not use the articles' wording.
# =============================================================================

TOPIC_ARTICLES = {
    # =========================================================================
    # COMPUTER SCIENCE & PROGRAMMING
    # =========================================================================
    "Machine Learning": {
        "url": "https://en.wikipedia.org/wiki/Machine_learning",
        "sections": {
            "Overview": [
                "Machine learning is a subset of artificial intelligence that provides systems the ability to automatically learn and improve from experience without being explicitly programmed.",
                "Machine learning focuses on the development of computer programs that can access data and use it to learn for themselves.",
                "The process of learning begins with observations or data, such as examples, direct experience, or instruction, in order to look for patterns in data.",
                "Machine learning algorithms build a model based on sample data, known as training data, in order to make predictions or decisions without being explicitly programmed to do so.",
                "Machine learning is closely related to computational statistics, which focuses on making predictions using computers.",
            ],
            "Types of Learning": [
                "Supervised learning algorithms build a mathematical model of a set of data that contains both the inputs and the desired outputs.",
                "Unsupervised learning algorithms take a set of data that contains only inputs, and find structure in the data, like grouping or clustering of data points.",
                "Reinforcement learning is an area of machine learning concerned with how software agents ought to take actions in an environment to maximize cumulative reward.",
                "Semi-supervised learning falls between unsupervised learning and supervised learning, using both labeled and unlabeled data for training.",
                "Self-supervised learning is a form of unsupervised learning where the data provides the supervision, often using part of the input to predict other parts.",
            ],
            "Applications": [
                "Machine learning is used in internet search engines, email filtering to sort out spam, websites to make personalized recommendations, and banking software to detect unusual transactions.",
                "Machine learning is also used for optical character recognition, computer vision, speech recognition, and natural language processing.",
                "In medicine, machine learning is used for medical diagnosis, drug discovery, and medical image analysis.",
                "Autonomous vehicles use machine learning for perception, path planning, and decision making in complex environments.",
                "Financial institutions use machine learning for credit scoring, algorithmic trading, and fraud detection.",
            ],
            "History": [
                "The term machine learning was coined in 1959 by Arthur Samuel, an American IBMer and pioneer in the field of computer gaming and artificial intelligence.",
                "Tom M. Mitchell provided a widely quoted, more formal definition of the algorithms studied in the machine learning field.",
                "In 1957, Frank Rosenblatt invented the perceptron, an early neural network that could learn from data.",
                "The 1980s saw the development of backpropagation, which enabled training of multi-layer neural networks.",
                "Deep learning emerged in the 2000s and 2010s, achieving breakthrough results in image recognition, speech recognition, and natural language processing.",
            ],
            "Challenges": [
                "Overfitting occurs when a model learns the training data too well, including noise and outliers, reducing its ability to generalize.",
                "The curse of dimensionality refers to various phenomena that arise when analyzing data in high-dimensional spaces.",
                "Bias in machine learning can lead to unfair or discriminatory outcomes, particularly when training data reflects historical biases.",
                "Interpretability and explainability remain challenges, especially for deep learning models that act as black boxes.",
                "Data quality and quantity significantly impact model performance, with garbage in leading to garbage out.",
            ],
        }
    },
    "Python (programming language)": {
        "url": "https://en.wikipedia.org/wiki/Python_(programming_language)",
        "sections": {
            "Overview": [
                "Python is a high-level, general-purpose programming language. Its design philosophy emphasizes code readability with the use of significant indentation.",
                "Python is dynamically typed and garbage-collected. It supports multiple programming paradigms, including structured, object-oriented and functional programming.",
                "Guido van Rossum began working on Python in the late 1980s as a successor to the ABC programming language and first released it in 1991.",
                "Python consistently ranks as one of the most popular programming languages, widely used in web development, data science, artificial intelligence, and scientific computing.",
                "The language's name is derived from the British comedy group Monty Python, not the snake.",
            ],
            "Features": [
                "Python uses dynamic typing and a combination of reference counting and a cycle-detecting garbage collector for memory management.",
                "Python features a comprehensive standard library. This library supports many Internet protocols such as HTTP, FTP, and SMTP.",
                "Python has a large and active community which contributes to an extensive ecosystem of third-party packages and tools.",
                "The Python Package Index (PyPI) hosts hundreds of thousands of third-party modules for Python.",
                "Python supports multiple programming paradigms, including procedural, object-oriented, and functional programming.",
            ],
            "Syntax and Semantics": [
                "Python uses whitespace indentation, rather than curly brackets or keywords, to delimit blocks. An increase in indentation comes after certain statements.",
                "Python's statements include the if statement for conditional execution, the for statement for iteration, and the def statement for defining functions.",
                "Python uses duck typing and has typed objects but untyped variable names, meaning variables can be reassigned to different types.",
                "List comprehensions provide a concise way to create lists based on existing lists or other iterables.",
                "Python supports generators, which are functions that can be paused and resumed, yielding values one at a time.",
            ],
            "Libraries and Frameworks": [
                "NumPy provides support for large, multi-dimensional arrays and matrices, along with mathematical functions to operate on these arrays.",
                "Pandas offers data structures and operations for manipulating numerical tables and time series data.",
                "Django is a high-level web framework that encourages rapid development and clean, pragmatic design.",
                "Flask is a lightweight WSGI web application framework designed to make getting started quick and easy.",
                "TensorFlow and PyTorch are popular deep learning frameworks used for building and training neural networks.",
            ],
            "History": [
                "Python was conceived in the late 1980s by Guido van Rossum at Centrum Wiskunde & Informatica (CWI) in the Netherlands.",
                "Python 2.0 was released in 2000, introducing list comprehensions and a garbage collection system capable of collecting reference cycles.",
                "Python 3.0 was released in 2008, designed to rectify fundamental design flaws in the language, and was not backward compatible with Python 2.",
                "Python 2.7 reached end of life on January 1, 2020, with no further updates or security patches.",
                "Python 3.9 introduced dictionary union operators, string methods for removing prefixes and suffixes, and type hinting generics in standard collections.",
            ],
        }
    },
    "Neural network": {
        "url": "https://en.wikipedia.org/wiki/Neural_network",
        "sections": {
            "Overview": [
                "A neural network is a network or circuit of biological neurons, or in a modern sense, an artificial neural network composed of artificial neurons or nodes.",
                "Artificial neural networks are computing systems inspired by the biological neural networks that constitute animal brains.",
                "Neural networks learn to perform tasks by considering examples, generally without being programmed with task-specific rules.",
                "The connections between neurons are called synapses, and they can transmit signals from one neuron to another.",
                "Neural networks are used for a variety of tasks including image and speech recognition, natural language processing, and playing games.",
            ],
            "Architecture": [
                "The neurons are typically organized in layers. Different layers may perform different transformations on their inputs.",
                "The input layer receives the input signal, and the output layer produces the final output. Between them are one or more hidden layers.",
                "Deep learning uses neural networks with many hidden layers, allowing the model to learn multiple levels of abstraction.",
                "Convolutional neural networks (CNNs) are designed for processing structured grid data such as images.",
                "Recurrent neural networks (RNNs) are designed for processing sequential data such as time series or natural language.",
            ],
            "Training": [
                "Neural networks learn by processing examples, each of which contains a known input and result, forming probability-weighted associations.",
                "Backpropagation is a widely used algorithm for training feedforward neural networks. It calculates the gradient of the loss function.",
                "Training typically proceeds by making small adjustments to the weights with the goal of reducing the overall loss function.",
                "Stochastic gradient descent and its variants are commonly used optimization algorithms for training neural networks.",
                "Regularization techniques like dropout and weight decay help prevent overfitting during training.",
            ],
            "Types": [
                "Feedforward neural networks are the simplest type of artificial neural network where information moves in only one direction.",
                "Recurrent neural networks have connections that form directed cycles, allowing them to maintain internal state.",
                "Long Short-Term Memory (LSTM) networks are a type of RNN capable of learning long-term dependencies.",
                "Generative adversarial networks (GANs) consist of two networks, a generator and a discriminator, that compete against each other.",
                "Transformer networks use self-attention mechanisms and have become the foundation for large language models.",
            ],
            "Applications": [
                "Image recognition systems use neural networks to identify objects, faces, and scenes in photographs and videos.",
                "Natural language processing applications include machine translation, sentiment analysis, and text generation.",
                "Speech recognition systems convert spoken language into text using deep neural networks.",
                "Autonomous vehicles use neural networks for perception, understanding their environment through cameras and sensors.",
                "Medical diagnosis systems use neural networks to detect diseases from medical images like X-rays and MRIs.",
            ],
        }
    },
    "Database": {
        "url": "https://en.wikipedia.org/wiki/Database",
        "sections": {
            "Overview": [
                "A database is an organized collection of data stored and accessed electronically. Small databases can be stored on a file system, while large databases are hosted on computer clusters.",
                "Databases are used to support internal operations of organizations and to underpin online interactions with customers and suppliers.",
                "A database management system (DBMS) is the software that interacts with end users, applications, and the database itself to capture and analyze the data.",
                "The DBMS additionally encompasses the core facilities provided to administer the database.",
                "The sum total of the database, the DBMS and the associated applications can be referred to as a database system.",
            ],
            "Types": [
                "Relational databases organize data into tables with rows and columns. SQL is used to query relational databases.",
                "NoSQL databases provide a mechanism for storage and retrieval of data that uses looser consistency models than relational databases.",
                "Graph databases use graph structures with nodes, edges, and properties to represent and store data. They are useful for analyzing interconnections.",
                "Document databases store data as semi-structured documents, typically in JSON or XML format.",
                "Key-value stores are the simplest type of NoSQL database, storing data as a collection of key-value pairs.",
                "Time-series databases are optimized for handling time-stamped or time-series data.",
            ],
            "Operations": [
                "The four basic operations of persistent storage are CRUD: Create, Read, Update, and Delete.",
                "Database transactions allow multiple operations to be grouped together so they either all succeed or all fail, maintaining data integrity.",
                "Indexing is a data structure technique to efficiently retrieve records from database files based on some attributes on which the indexing has been done.",
                "Query optimization improves the performance of database queries by choosing the most efficient execution plan.",
                "Database normalization organizes data to reduce redundancy and improve data integrity.",
            ],
            "ACID Properties": [
                "Atomicity ensures that each transaction is treated as a single unit, which either succeeds completely or fails completely.",
                "Consistency ensures that a transaction can only bring the database from one valid state to another.",
                "Isolation ensures that concurrent execution of transactions leaves the database in the same state as if transactions were executed sequentially.",
                "Durability guarantees that once a transaction has been committed, it will remain committed even in the case of a system failure.",
            ],
            "History": [
                "The term database appeared in the early 1960s, and its use became more general by the late 1960s.",
                "Edgar F. Codd proposed the relational model for database management in 1970, which became the basis for SQL.",
                "The first commercial relational database management systems were released in the late 1970s.",
                "NoSQL databases emerged in the late 2000s to address scalability and flexibility needs of web applications.",
                "NewSQL databases emerged in the 2010s, combining the scalability of NoSQL with the ACID guarantees of traditional databases.",
            ],
        }
    },
    "Kubernetes": {
        "url": "https://en.wikipedia.org/wiki/Kubernetes",
        "sections": {
            "Overview": [
                "Kubernetes is an open-source container orchestration system for automating software deployment, scaling, and management.",
                "Originally designed by Google, Kubernetes is now maintained by the Cloud Native Computing Foundation.",
                "Kubernetes works with many container runtimes, including Docker, containerd, and CRI-O.",
                "The name Kubernetes originates from Greek, meaning helmsman or pilot, and is often abbreviated as K8s.",
                "Kubernetes has become the de facto standard for container orchestration in cloud-native applications.",
            ],
            "Architecture": [
                "A Kubernetes cluster consists of a set of worker machines, called nodes, that run containerized applications.",
                "The control plane manages the worker nodes and the Pods in the cluster. It makes global decisions about the cluster.",
                "Pods are the smallest deployable units of computing that you can create and manage in Kubernetes.",
                "The API server is the front end for the Kubernetes control plane, exposing the Kubernetes API.",
                "etcd is a consistent and highly-available key-value store used as Kubernetes' backing store for all cluster data.",
                "The scheduler watches for newly created Pods with no assigned node, and selects a node for them to run on.",
            ],
            "Features": [
                "Kubernetes provides service discovery and load balancing. It can expose a container using DNS name or their own IP address.",
                "Kubernetes automatically mounts storage systems of your choice, such as local storage, public cloud providers, and network storage systems.",
                "Kubernetes restarts containers that fail, replaces and reschedules containers when nodes die, and kills containers that don't respond to health checks.",
                "Horizontal Pod Autoscaler automatically scales the number of Pods based on observed CPU utilization or other metrics.",
                "Rolling updates allow deployments to be updated with zero downtime by incrementally updating Pods instances with new ones.",
            ],
            "Objects": [
                "Deployments provide declarative updates for Pods and ReplicaSets, describing the desired state of the application.",
                "Services define a logical set of Pods and a policy by which to access them, often called a microservice.",
                "ConfigMaps allow you to decouple configuration artifacts from image content to keep containerized applications portable.",
                "Secrets store and manage sensitive information, such as passwords, OAuth tokens, and SSH keys.",
                "Namespaces provide a mechanism for isolating groups of resources within a single cluster.",
            ],
            "Ecosystem": [
                "Helm is a package manager for Kubernetes that helps define, install, and upgrade complex Kubernetes applications.",
                "Istio is a service mesh that provides traffic management, security, and observability for microservices.",
                "Prometheus is commonly used with Kubernetes for monitoring and alerting.",
                "Kubernetes operators extend the Kubernetes API to manage complex stateful applications.",
                "kubectl is the command-line tool for interacting with Kubernetes clusters.",
            ],
        }
    },
    "REST": {
        "url": "https://en.wikipedia.org/wiki/Representational_state_transfer",
        "sections": {
            "Overview": [
                "Representational state transfer (REST) is a software architectural style that describes a uniform interface between physically separate components.",
                "REST has been employed throughout the software industry to create stateless, reliable web-based applications.",
                "An API that follows the REST architectural style is called a RESTful API.",
                "REST was defined by Roy Fielding in his 2000 PhD dissertation at UC Irvine.",
                "REST provides a set of constraints for creating web services that are scalable, performant, and maintainable.",
            ],
            "Principles": [
                "REST is based on a client-server model where the server provides resources and the client requests them.",
                "RESTful systems must be stateless, meaning each request from client to server must contain all the information needed to understand the request.",
                "REST uses standard HTTP methods like GET, POST, PUT, and DELETE for operations on resources.",
                "Responses must implicitly or explicitly define themselves as cacheable or non-cacheable.",
                "A uniform interface simplifies and decouples the architecture, enabling each part to evolve independently.",
            ],
            "Design": [
                "Resources in REST are identified using URIs (Uniform Resource Identifiers). Each resource has a unique URI.",
                "REST APIs typically return data in JSON or XML format, with JSON being the most common modern choice.",
                "Proper HTTP status codes should be returned: 200 for success, 404 for not found, 500 for server errors.",
                "REST APIs should use nouns, not verbs, in endpoint paths. For example, /users instead of /getUsers.",
                "Pagination, filtering, and sorting should be handled through query parameters.",
            ],
            "HTTP Methods": [
                "GET requests are used to retrieve a representation of a resource. GET requests should only retrieve data.",
                "POST is used to submit an entity to the specified resource, often causing a change in state on the server.",
                "PUT replaces all current representations of the target resource with the request payload.",
                "PATCH applies partial modifications to a resource.",
                "DELETE removes the specified resource.",
            ],
            "Best Practices": [
                "Version your API using URL path versioning like /api/v1/ or header versioning.",
                "Use HATEOAS (Hypermedia as the Engine of Application State) to provide links to related resources.",
                "Implement proper error handling with meaningful error messages and appropriate HTTP status codes.",
                "Use SSL/TLS for all API endpoints to ensure secure data transmission.",
                "Document your API thoroughly using tools like OpenAPI/Swagger.",
            ],
        }
    },
    "Git": {
        "url": "https://en.wikipedia.org/wiki/Git",
        "sections": {
            "Overview": [
                "Git is a distributed version control system that tracks changes in any set of computer files, usually used for coordinating work among programmers.",
                "Git was created by Linus Torvalds in 2005 for development of the Linux kernel, with other kernel developers contributing to its initial development.",
                "Git is free and open-source software distributed under the GPL-2.0-only license.",
                "Git is designed for handling everything from small to very large projects with speed and efficiency.",
                "Git is the most widely used modern version control system in the world today.",
            ],
            "Features": [
                "Git has strong support for non-linear development with rapid branching and merging, and includes specific tools for visualizing navigation of non-linear history.",
                "Every Git directory on every computer is a full-fledged repository with complete history and version-tracking abilities.",
                "Git supports rapid branching and merging, and includes specific tools for visualizing and navigating a non-linear development history.",
                "Git uses SHA-1 hashes to identify commits, ensuring data integrity.",
                "Git's staging area allows developers to format and review commits before completing the commit.",
            ],
            "Commands": [
                "git init initializes a new Git repository. git clone creates a copy of an existing repository.",
                "git add stages changes for commit. git commit records staged changes with a message describing what was changed.",
                "git push uploads local repository content to a remote repository. git pull fetches and downloads content from a remote repository.",
                "git branch lists, creates, or deletes branches. git checkout switches branches or restores working tree files.",
                "git merge joins two or more development histories together. git rebase reapplies commits on top of another base tip.",
            ],
            "Workflows": [
                "The centralized workflow uses a central repository as the single source of truth for all developers.",
                "Feature branch workflow creates a new branch for each feature, keeping the main branch clean.",
                "Gitflow is a branching model that uses feature branches and multiple primary branches.",
                "Forking workflow is commonly used in open source projects, where each developer has their own fork.",
                "Trunk-based development encourages small, frequent commits directly to the main branch.",
            ],
            "Hosting Services": [
                "GitHub is the largest host for Git repositories, with over 100 million repositories.",
                "GitLab provides Git repository hosting with additional DevOps features like CI/CD pipelines.",
                "Bitbucket offers Git repository hosting with integration for Jira and other Atlassian products.",
                "Azure DevOps provides Git repositories along with project management and CI/CD capabilities.",
                "Self-hosted options include GitLab Community Edition and Gitea for organizations requiring on-premises hosting.",
            ],
        }
    },
    "Cryptography": {
        "url": "https://en.wikipedia.org/wiki/Cryptography",
        "sections": {
            "Overview": [
                "Cryptography is the practice and study of techniques for secure communication in the presence of adversarial behavior.",
                "Modern cryptography exists at the intersection of mathematics, computer science, electrical engineering, communication science, and physics.",
                "Cryptography prior to the modern age was effectively synonymous with encryption, converting information from a readable state to unintelligible nonsense.",
                "Modern cryptography is heavily based on mathematical theory and computer science practice.",
                "Cryptographic algorithms are designed around computational hardness assumptions, making them hard to break in practice.",
            ],
            "Types": [
                "Symmetric-key cryptography uses the same key for both encryption and decryption. AES is a widely used symmetric algorithm.",
                "Public-key cryptography uses pairs of keys: public keys for encryption and private keys for decryption. RSA is a common example.",
                "Hash functions take input of any length and produce a fixed-length output. SHA-256 is widely used for data integrity verification.",
                "Elliptic curve cryptography provides equivalent security to RSA with smaller key sizes.",
                "Post-quantum cryptography focuses on algorithms that are resistant to attacks by quantum computers.",
            ],
            "Applications": [
                "Cryptography enables secure online banking, e-commerce transactions, and private communications.",
                "Digital signatures use cryptography to verify the authenticity and integrity of digital messages or documents.",
                "TLS/SSL protocols use cryptography to secure communications over the internet, such as HTTPS for web browsing.",
                "Cryptocurrency systems like Bitcoin use cryptographic hash functions and digital signatures.",
                "End-to-end encryption in messaging apps ensures only communicating users can read the messages.",
            ],
            "History": [
                "The earliest known use of cryptography dates back to ancient Egypt, around 1900 BCE.",
                "The Caesar cipher, used by Julius Caesar, is one of the earliest known substitution ciphers.",
                "The Enigma machine, used by Nazi Germany, was cracked by Allied cryptanalysts during World War II.",
                "The Data Encryption Standard (DES) was adopted as a federal standard in 1977.",
                "RSA, the first practical public-key cryptosystem, was described in 1977 by Rivest, Shamir, and Adleman.",
            ],
            "Modern Standards": [
                "AES (Advanced Encryption Standard) replaced DES and is now the standard for symmetric encryption.",
                "RSA-2048 is commonly used for secure data transmission, though larger key sizes are recommended for long-term security.",
                "SHA-256 is part of the SHA-2 family and is widely used for digital signatures and blockchain.",
                "TLS 1.3 is the latest version of the Transport Layer Security protocol, offering improved security and performance.",
                "NIST is currently standardizing post-quantum cryptographic algorithms to prepare for quantum computing threats.",
            ],
        }
    },
    # =========================================================================
    # ADDITIONAL TECH TOPICS
    # =========================================================================
    "Docker": {
        "url": "https://en.wikipedia.org/wiki/Docker_(software)",
        "sections": {
            "Overview": [
                "Docker is a set of platform as a service products that use OS-level virtualization to deliver software in packages called containers.",
                "Containers are isolated from one another and bundle their own software, libraries and configuration files.",
                "Docker enables developers to package applications with all of their dependencies into a standardized unit for software development.",
                "Docker containers can run on any machine that has Docker installed, regardless of the underlying operating system.",
                "Docker was first released in 2013 and has become the industry standard for containerization.",
            ],
            "Architecture": [
                "Docker uses a client-server architecture. The Docker client talks to the Docker daemon, which does the heavy lifting.",
                "Docker images are read-only templates used to create containers. Images are built from Dockerfiles.",
                "Docker containers are runnable instances of images. You can create, start, stop, move, or delete a container.",
                "Docker registries store Docker images. Docker Hub is a public registry that anyone can use.",
                "Docker Compose is a tool for defining and running multi-container Docker applications.",
            ],
            "Benefits": [
                "Containers provide consistent environments from development to production, eliminating 'works on my machine' problems.",
                "Docker enables microservices architecture by allowing each service to run in its own container.",
                "Containers are lightweight and start almost instantly, unlike traditional virtual machines.",
                "Docker images are versioned, allowing easy rollback to previous versions of applications.",
                "Resource utilization is improved as containers share the host OS kernel rather than requiring a full OS per instance.",
            ],
            "Commands": [
                "docker build creates an image from a Dockerfile. docker run creates and starts a container from an image.",
                "docker pull downloads an image from a registry. docker push uploads an image to a registry.",
                "docker ps lists running containers. docker images lists available images on the local system.",
                "docker stop stops a running container. docker rm removes a stopped container.",
                "docker-compose up starts all services defined in a docker-compose.yml file.",
            ],
        }
    },
    "JavaScript": {
        "url": "https://en.wikipedia.org/wiki/JavaScript",
        "sections": {
            "Overview": [
                "JavaScript is a high-level, just-in-time compiled language that conforms to the ECMAScript specification.",
                "JavaScript has curly-bracket syntax, dynamic typing, prototype-based object-orientation, and first-class functions.",
                "JavaScript is one of the core technologies of the World Wide Web, alongside HTML and CSS.",
                "Over 97% of websites use JavaScript on the client side for web page behavior.",
                "JavaScript engines were originally used only in web browsers, but are now core components of servers and applications.",
            ],
            "Features": [
                "JavaScript supports event-driven, functional, and imperative programming styles.",
                "First-class functions mean functions can be passed as arguments, returned from functions, and assigned to variables.",
                "Closures allow functions to access variables from their enclosing scope even after the outer function has returned.",
                "Prototypal inheritance allows objects to inherit directly from other objects.",
                "Promises and async/await provide elegant handling of asynchronous operations.",
            ],
            "Runtime Environments": [
                "Web browsers include JavaScript engines such as V8 (Chrome), SpiderMonkey (Firefox), and JavaScriptCore (Safari).",
                "Node.js allows JavaScript to run on the server side, enabling full-stack JavaScript development.",
                "Deno is a secure runtime for JavaScript and TypeScript, created by the original creator of Node.js.",
                "Bun is a fast JavaScript runtime designed as a drop-in replacement for Node.js.",
                "Electron enables building cross-platform desktop applications using JavaScript, HTML, and CSS.",
            ],
            "Modern JavaScript": [
                "ES6 (ECMAScript 2015) introduced major features including let/const, arrow functions, classes, and modules.",
                "Template literals allow embedded expressions and multi-line strings.",
                "Destructuring assignment extracts values from arrays or properties from objects into distinct variables.",
                "The spread operator allows an iterable to be expanded in places where zero or more arguments are expected.",
                "Optional chaining (?.) allows reading nested properties without explicit null checks at each level.",
            ],
            "Frameworks": [
                "React is a JavaScript library for building user interfaces, developed by Facebook.",
                "Vue.js is a progressive framework for building user interfaces, designed for incremental adoption.",
                "Angular is a platform and framework for building single-page client applications using HTML and TypeScript.",
                "Svelte is a compiler that generates minimal and highly optimized JavaScript code.",
                "Next.js is a React framework that enables server-side rendering and static site generation.",
            ],
        }
    },
    "Linux": {
        "url": "https://en.wikipedia.org/wiki/Linux",
        "sections": {
            "Overview": [
                "Linux is a family of open-source Unix-like operating systems based on the Linux kernel.",
                "The Linux kernel was first released by Linus Torvalds on September 17, 1991.",
                "Linux is typically packaged as a Linux distribution, which includes the kernel and supporting software.",
                "Linux is one of the most prominent examples of free and open-source software collaboration.",
                "Linux runs on a wide variety of hardware, from supercomputers to embedded devices.",
            ],
            "Distributions": [
                "Ubuntu is one of the most popular Linux distributions, known for its ease of use and regular release cycle.",
                "Debian is a foundational distribution known for its stability and the basis for many other distributions.",
                "Fedora is a cutting-edge distribution sponsored by Red Hat, featuring the latest technologies.",
                "Arch Linux is a rolling release distribution that gives users complete control over their system.",
                "CentOS Stream is a development platform for the next version of Red Hat Enterprise Linux.",
            ],
            "Architecture": [
                "The Linux kernel is a monolithic kernel that manages system resources and hardware.",
                "The GNU userland provides most of the system utilities and libraries.",
                "The file system hierarchy standard defines the directory structure and directory contents.",
                "The init system, such as systemd, manages system initialization and service management.",
                "The X Window System or Wayland provides the graphical display server.",
            ],
            "Usage": [
                "Linux powers the majority of web servers, including those running popular websites like Google and Facebook.",
                "Android, the most popular mobile operating system, is based on the Linux kernel.",
                "Linux runs on all of the world's 500 most powerful supercomputers.",
                "Linux is widely used in embedded systems, from routers to smart TVs.",
                "Cloud computing platforms like AWS, Google Cloud, and Azure primarily run Linux instances.",
            ],
            "Commands": [
                "ls lists directory contents. cd changes the current directory. pwd prints the working directory.",
                "grep searches for patterns in files. find searches for files in a directory hierarchy.",
                "chmod changes file permissions. chown changes file ownership.",
                "ps displays process status. top shows system processes in real-time. kill terminates processes.",
                "apt, yum, and pacman are package managers for different distributions.",
            ],
        }
    },
    "TCP/IP": {
        "url": "https://en.wikipedia.org/wiki/Internet_protocol_suite",
        "sections": {
            "Overview": [
                "The Internet protocol suite, commonly known as TCP/IP, provides end-to-end data communication.",
                "TCP/IP specifies how data should be packetized, addressed, transmitted, routed, and received.",
                "The model is organized into four abstraction layers: link, internet, transport, and application.",
                "TCP/IP was developed by DARPA and became the standard protocol for the ARPANET.",
                "The protocol suite is named after two of its main protocols: TCP and IP.",
            ],
            "Layers": [
                "The link layer operates on local network connections, handling physical addressing and media access.",
                "The internet layer handles addressing and routing between networks, with IP being the primary protocol.",
                "The transport layer provides end-to-end communication services, with TCP and UDP being the main protocols.",
                "The application layer provides process-to-process communication, including HTTP, FTP, SMTP, and DNS.",
            ],
            "IP Protocol": [
                "IPv4 uses 32-bit addresses, providing approximately 4.3 billion unique addresses.",
                "IPv6 uses 128-bit addresses, providing a virtually unlimited number of unique addresses.",
                "IP addresses are divided into network and host portions using subnet masks.",
                "NAT (Network Address Translation) allows multiple devices to share a single public IP address.",
                "DHCP automatically assigns IP addresses to devices on a network.",
            ],
            "TCP Protocol": [
                "TCP provides reliable, ordered, and error-checked delivery of data between applications.",
                "TCP uses a three-way handshake (SYN, SYN-ACK, ACK) to establish connections.",
                "Flow control prevents a fast sender from overwhelming a slow receiver.",
                "Congestion control prevents network congestion by adjusting the rate of data transmission.",
                "TCP guarantees delivery through acknowledgments and retransmission of lost packets.",
            ],
            "UDP Protocol": [
                "UDP provides connectionless communication with minimal protocol overhead.",
                "UDP does not guarantee delivery, ordering, or duplicate protection.",
                "UDP is faster than TCP and is used for time-sensitive applications like video streaming and gaming.",
                "DNS queries typically use UDP for their simplicity and speed.",
                "VoIP applications use UDP to minimize latency in real-time communication.",
            ],
        }
    },
    "SQL": {
        "url": "https://en.wikipedia.org/wiki/SQL",
        "sections": {
            "Overview": [
                "SQL (Structured Query Language) is a domain-specific language used for managing relational databases.",
                "SQL was initially developed at IBM in the early 1970s by Donald D. Chamberlin and Raymond F. Boyce.",
                "SQL became an ANSI standard in 1986 and an ISO standard in 1987.",
                "Despite being standardized, most SQL implementations have proprietary extensions.",
                "SQL is used by most relational database management systems, including MySQL, PostgreSQL, Oracle, and SQL Server.",
            ],
            "Data Definition": [
                "CREATE TABLE creates a new table in the database with specified columns and data types.",
                "ALTER TABLE modifies an existing table structure, adding or removing columns.",
                "DROP TABLE removes a table and all its data from the database.",
                "CREATE INDEX creates an index to speed up data retrieval operations.",
                "Constraints like PRIMARY KEY, FOREIGN KEY, and UNIQUE enforce data integrity rules.",
            ],
            "Data Manipulation": [
                "SELECT retrieves data from one or more tables based on specified conditions.",
                "INSERT adds new rows to a table with specified values.",
                "UPDATE modifies existing data in a table based on conditions.",
                "DELETE removes rows from a table based on conditions.",
                "MERGE combines insert and update operations, also known as upsert.",
            ],
            "Joins": [
                "INNER JOIN returns rows that have matching values in both tables.",
                "LEFT JOIN returns all rows from the left table and matched rows from the right table.",
                "RIGHT JOIN returns all rows from the right table and matched rows from the left table.",
                "FULL OUTER JOIN returns all rows when there is a match in either table.",
                "CROSS JOIN returns the Cartesian product of the two tables.",
            ],
            "Advanced Features": [
                "Subqueries are queries nested inside another query, used in SELECT, FROM, or WHERE clauses.",
                "Window functions perform calculations across a set of table rows related to the current row.",
                "Common Table Expressions (CTEs) define temporary named result sets for use in queries.",
                "Stored procedures are prepared SQL code that can be saved and reused.",
                "Triggers automatically execute SQL code when specified events occur on a table.",
            ],
        }
    },
    "HTML": {
        "url": "https://en.wikipedia.org/wiki/HTML",
        "sections": {
            "Overview": [
                "HTML (HyperText Markup Language) is the standard markup language for documents designed to be displayed in a web browser.",
                "HTML describes the structure of a web page semantically and originally included cues for its appearance.",
                "HTML elements are the building blocks of HTML pages, delineated by tags written using angle brackets.",
                "HTML can embed programs written in scripting languages such as JavaScript to affect web page behavior.",
                "The HTML specification is maintained by the World Wide Web Consortium (W3C) and WHATWG.",
            ],
            "Elements": [
                "The html element is the root element of an HTML page.",
                "The head element contains meta information about the document, including title and links to stylesheets.",
                "The body element contains the visible page content.",
                "Heading elements h1 through h6 define different levels of headings.",
                "The p element defines a paragraph, and div and span are generic containers.",
            ],
            "Semantic HTML": [
                "The header element represents introductory content or a set of navigational links.",
                "The nav element defines a section containing navigation links.",
                "The main element represents the dominant content of the body of the document.",
                "The article element represents a self-contained composition, like a blog post or news story.",
                "The footer element represents a footer for a section or page.",
            ],
            "Forms": [
                "The form element creates an HTML form for user input.",
                "Input elements allow users to enter data, with types including text, password, email, and checkbox.",
                "The select element creates a dropdown list.",
                "The textarea element defines a multi-line text input control.",
                "Form validation can be performed using HTML5 attributes like required, pattern, and min/max.",
            ],
            "HTML5 Features": [
                "HTML5 introduced native audio and video elements for embedding media content.",
                "The canvas element allows for dynamic, scriptable rendering of 2D shapes and images.",
                "Web Storage provides mechanisms for storing data in the browser.",
                "Geolocation API allows websites to request the user's location.",
                "Web Workers enable running scripts in background threads.",
            ],
        }
    },
    "CSS": {
        "url": "https://en.wikipedia.org/wiki/CSS",
        "sections": {
            "Overview": [
                "CSS (Cascading Style Sheets) is a style sheet language used for describing the presentation of a document written in HTML.",
                "CSS is designed to enable the separation of content and presentation, including layout, colors, and fonts.",
                "CSS was first proposed by Håkon Wium Lie in 1994 while working at CERN.",
                "The CSS specification is maintained by the World Wide Web Consortium (W3C).",
                "CSS is one of the core technologies of the World Wide Web, alongside HTML and JavaScript.",
            ],
            "Selectors": [
                "Element selectors target HTML elements by their tag name.",
                "Class selectors target elements with a specific class attribute, prefixed with a period.",
                "ID selectors target a single element with a specific id attribute, prefixed with a hash.",
                "Attribute selectors target elements based on their attributes or attribute values.",
                "Pseudo-classes like :hover and :focus target elements in specific states.",
            ],
            "Box Model": [
                "The CSS box model describes the rectangular boxes generated for elements in the document tree.",
                "Content is the actual content of the element, where text and images appear.",
                "Padding is the space between the content and the border.",
                "Border surrounds the padding and content.",
                "Margin is the space outside the border, separating elements from each other.",
            ],
            "Layout": [
                "Flexbox is a one-dimensional layout method for arranging items in rows or columns.",
                "Grid is a two-dimensional layout system for creating complex layouts with rows and columns.",
                "Float was traditionally used for layout but is now primarily used for wrapping text around images.",
                "Position property values include static, relative, absolute, fixed, and sticky.",
                "Display property controls the display behavior of elements.",
            ],
            "Modern CSS": [
                "CSS Variables (custom properties) allow values to be defined once and reused throughout the stylesheet.",
                "CSS animations allow elements to gradually change from one style to another.",
                "Media queries enable responsive design by applying different styles based on device characteristics.",
                "CSS transforms allow elements to be rotated, scaled, skewed, or translated.",
                "CSS transitions provide smooth changes between property values over a specified duration.",
            ],
        }
    },
    "Artificial Intelligence": {
        "url": "https://en.wikipedia.org/wiki/Artificial_intelligence",
        "sections": {
            "Overview": [
                "Artificial intelligence (AI) is intelligence demonstrated by machines, as opposed to natural intelligence displayed by animals and humans.",
                "AI research has been defined as the field of study of intelligent agents, which refers to any system that perceives its environment and takes actions.",
                "The term artificial intelligence was coined in 1956 at a conference at Dartmouth College.",
                "AI applications include advanced web search engines, recommendation systems, speech recognition, self-driving cars, and generative AI tools.",
                "AI is a broad field encompassing many techniques, from rule-based systems to deep learning.",
            ],
            "Approaches": [
                "Symbolic AI uses human-readable representations of problems and logic for reasoning.",
                "Machine learning enables systems to learn from data without being explicitly programmed.",
                "Deep learning uses neural networks with many layers to learn hierarchical representations.",
                "Reinforcement learning trains agents through reward and punishment in an environment.",
                "Hybrid approaches combine multiple AI techniques to leverage their respective strengths.",
            ],
            "Applications": [
                "Natural language processing enables machines to understand and generate human language.",
                "Computer vision allows machines to interpret and make decisions based on visual data.",
                "Robotics combines AI with mechanical engineering to create autonomous machines.",
                "Expert systems encode human expertise to solve complex problems in specific domains.",
                "Generative AI creates new content, including text, images, music, and code.",
            ],
            "Ethics and Safety": [
                "AI bias can perpetuate or amplify existing societal biases present in training data.",
                "AI safety research focuses on ensuring AI systems behave as intended without harmful side effects.",
                "The alignment problem concerns ensuring AI goals remain aligned with human values.",
                "Explainable AI aims to make AI decision-making processes transparent and understandable.",
                "Regulation and governance frameworks are being developed to address AI risks and ensure responsible development.",
            ],
            "History": [
                "Alan Turing proposed the Turing test in 1950 as a measure of machine intelligence.",
                "The AI winter refers to periods of reduced funding and interest in AI research, notably in the 1970s and late 1980s.",
                "IBM's Deep Blue defeated world chess champion Garry Kasparov in 1997.",
                "AlphaGo, developed by DeepMind, defeated world Go champion Lee Sedol in 2016.",
                "Large language models like GPT and Claude have demonstrated remarkable capabilities in natural language understanding and generation.",
            ],
        }
    },
    "Cloud Computing": {
        "url": "https://en.wikipedia.org/wiki/Cloud_computing",
        "sections": {
            "Overview": [
                "Cloud computing is the on-demand availability of computer system resources, especially data storage and computing power.",
                "Cloud computing relies on sharing of resources to achieve coherence and economies of scale.",
                "The term 'cloud' is used as a metaphor for the Internet, based on the cloud drawing used to represent networks.",
                "Cloud computing enables ubiquitous, convenient, on-demand network access to a shared pool of configurable computing resources.",
                "Major cloud service providers include Amazon Web Services, Microsoft Azure, and Google Cloud Platform.",
            ],
            "Service Models": [
                "Infrastructure as a Service (IaaS) provides virtualized computing resources over the internet.",
                "Platform as a Service (PaaS) provides a platform allowing customers to develop, run, and manage applications.",
                "Software as a Service (SaaS) delivers software applications over the internet, on a subscription basis.",
                "Function as a Service (FaaS) enables serverless computing, executing code in response to events.",
                "Container as a Service (CaaS) provides container-based virtualization through a cloud provider.",
            ],
            "Deployment Models": [
                "Public cloud services are available to any customer and are hosted by cloud providers.",
                "Private cloud is dedicated infrastructure operated solely for a single organization.",
                "Hybrid cloud combines public and private clouds, allowing data and applications to be shared between them.",
                "Multi-cloud strategies use services from multiple cloud providers to avoid vendor lock-in.",
                "Edge computing processes data closer to where it's generated, reducing latency.",
            ],
            "Benefits": [
                "Cost efficiency is achieved through pay-as-you-go pricing and elimination of capital expenditure.",
                "Scalability allows resources to be scaled up or down based on demand.",
                "Reliability is enhanced through redundancy and geographic distribution of resources.",
                "Security is often improved through cloud providers' dedicated security teams and compliance certifications.",
                "Agility enables rapid deployment and iteration of applications.",
            ],
            "Services": [
                "Compute services provide virtual machines, containers, and serverless functions.",
                "Storage services offer object storage, block storage, and file storage solutions.",
                "Database services provide managed relational and NoSQL database solutions.",
                "Networking services include virtual private clouds, load balancers, and content delivery networks.",
                "AI and ML services provide pre-built models and tools for building intelligent applications.",
            ],
        }
    },
    "Blockchain": {
        "url": "https://en.wikipedia.org/wiki/Blockchain",
        "sections": {
            "Overview": [
                "A blockchain is a distributed ledger with growing lists of records (blocks) that are securely linked together via cryptographic hashes.",
                "Each block contains a cryptographic hash of the previous block, a timestamp, and transaction data.",
                "Blockchain technology was invented by Satoshi Nakamoto in 2008 for use as the public distributed ledger of Bitcoin.",
                "The blockchain is maintained by a network of nodes, each storing a complete copy of the ledger.",
                "Once recorded, the data in a block cannot be altered retroactively without altering all subsequent blocks.",
            ],
            "How It Works": [
                "Transactions are broadcast to a network of peer-to-peer computers scattered across the world.",
                "The network of nodes confirms the validity of transactions using algorithms.",
                "Once confirmed, transactions are combined with other transactions to create a new block of data.",
                "The new block is added to the existing blockchain in a way that is permanent and unalterable.",
                "Consensus mechanisms like Proof of Work or Proof of Stake ensure agreement among nodes.",
            ],
            "Consensus Mechanisms": [
                "Proof of Work requires miners to solve complex mathematical puzzles to validate transactions and create new blocks.",
                "Proof of Stake selects validators based on the amount of cryptocurrency they hold and are willing to lock up as collateral.",
                "Delegated Proof of Stake allows token holders to vote for delegates who will validate transactions.",
                "Proof of Authority relies on a set of approved validators who are given the power to validate transactions.",
                "Different consensus mechanisms offer various trade-offs between security, decentralization, and energy efficiency.",
            ],
            "Applications": [
                "Cryptocurrencies like Bitcoin and Ethereum use blockchain as their underlying technology.",
                "Smart contracts are self-executing contracts with the terms directly written into code.",
                "Supply chain management uses blockchain to track the provenance and movement of goods.",
                "Decentralized finance (DeFi) provides financial services without traditional intermediaries.",
                "Non-fungible tokens (NFTs) use blockchain to verify ownership of unique digital assets.",
            ],
            "Challenges": [
                "Scalability remains a challenge, with many blockchains processing fewer transactions per second than traditional systems.",
                "Energy consumption of Proof of Work blockchains has raised environmental concerns.",
                "Regulatory uncertainty exists as governments work to understand and regulate blockchain technology.",
                "Interoperability between different blockchain networks is still being developed.",
                "User experience and complexity can be barriers to mainstream adoption.",
            ],
        }
    },
    "Agile Software Development": {
        "url": "https://en.wikipedia.org/wiki/Agile_software_development",
        "sections": {
            "Overview": [
                "Agile software development is an approach to software development under which requirements and solutions evolve through collaborative effort.",
                "It advocates adaptive planning, evolutionary development, early delivery, and continual improvement.",
                "The Agile Manifesto was published in 2001 by seventeen software developers.",
                "Agile emphasizes flexibility in responding to change over following a strict plan.",
                "Agile methods break products into small increments that provide value to customers.",
            ],
            "Principles": [
                "Customer satisfaction through early and continuous delivery of valuable software.",
                "Welcome changing requirements, even late in development, for the customer's competitive advantage.",
                "Deliver working software frequently, from a couple of weeks to a couple of months.",
                "Business people and developers must work together daily throughout the project.",
                "The most efficient method of conveying information is face-to-face conversation.",
            ],
            "Scrum": [
                "Scrum is an agile framework for developing, delivering, and sustaining complex products.",
                "The Product Owner defines features and prioritizes the product backlog.",
                "The Scrum Master facilitates the process and removes impediments.",
                "The Development Team is cross-functional and self-organizing.",
                "Sprints are fixed-length iterations, typically two to four weeks long.",
            ],
            "Kanban": [
                "Kanban is a visual system for managing work as it moves through a process.",
                "Work items are visualized on a Kanban board, moving from left to right as they progress.",
                "Work in progress (WIP) limits prevent overloading the team with too many tasks.",
                "The focus is on continuous delivery without overburdening the development team.",
                "Kanban can be applied to any process, not just software development.",
            ],
            "Practices": [
                "Daily standups are short meetings where team members share progress and blockers.",
                "Sprint planning defines what can be delivered in the upcoming sprint.",
                "Sprint review demonstrates completed work to stakeholders at the end of each sprint.",
                "Retrospectives reflect on the past sprint to identify improvements.",
                "Continuous integration and continuous delivery automate testing and deployment.",
            ],
        }
    },
    "API": {
        "url": "https://en.wikipedia.org/wiki/API",
        "sections": {
            "Overview": [
                "An application programming interface (API) is a way for two or more computer programs to communicate with each other.",
                "APIs define the kinds of calls or requests that can be made, how to make them, and the data formats to use.",
                "APIs abstract the underlying implementation and only expose objects or actions the developer needs.",
                "APIs are used extensively in computing, forming the backbone of modern software architecture.",
                "The term API was first used in a 1968 paper describing software that interfaces with other software.",
            ],
            "Types": [
                "Web APIs allow applications to communicate over the internet using HTTP protocols.",
                "Library APIs provide functions that other software can call directly.",
                "Operating system APIs provide access to system resources and hardware.",
                "Database APIs allow applications to interact with database management systems.",
                "Hardware APIs enable software to interact with hardware components.",
            ],
            "Web API Standards": [
                "REST (Representational State Transfer) is an architectural style for designing networked applications.",
                "SOAP (Simple Object Access Protocol) is a protocol for exchanging structured information in web services.",
                "GraphQL is a query language for APIs that allows clients to request exactly the data they need.",
                "gRPC is a high-performance RPC framework that uses Protocol Buffers for serialization.",
                "WebSocket APIs enable real-time, bidirectional communication between clients and servers.",
            ],
            "Design Principles": [
                "Consistency in naming conventions and response formats improves developer experience.",
                "Versioning allows APIs to evolve without breaking existing clients.",
                "Authentication and authorization ensure secure access to API resources.",
                "Rate limiting protects APIs from abuse and ensures fair usage.",
                "Documentation should be comprehensive, accurate, and include examples.",
            ],
            "API Management": [
                "API gateways provide a single entry point for all API calls, handling routing, authentication, and rate limiting.",
                "API documentation tools like Swagger/OpenAPI automatically generate interactive documentation.",
                "API testing ensures reliability and correctness of API behavior.",
                "API monitoring tracks performance, availability, and usage patterns.",
                "API versioning strategies include URL versioning, header versioning, and query parameter versioning.",
            ],
        }
    },
    "DevOps": {
        "url": "https://en.wikipedia.org/wiki/DevOps",
        "sections": {
            "Overview": [
                "DevOps is a set of practices that combines software development (Dev) and IT operations (Ops).",
                "The goal is to shorten the systems development life cycle and provide continuous delivery with high software quality.",
                "DevOps is complementary to Agile software development, with several DevOps aspects derived from Agile.",
                "The term was popularized through a series of DevOpsDays events starting in 2009.",
                "DevOps emphasizes collaboration, communication, and integration between software developers and IT professionals.",
            ],
            "Principles": [
                "Continuous integration involves automatically building and testing code changes frequently.",
                "Continuous delivery ensures that code is always in a deployable state.",
                "Infrastructure as Code manages infrastructure through version-controlled configuration files.",
                "Monitoring and logging provide visibility into application performance and behavior.",
                "Communication and collaboration break down silos between development and operations teams.",
            ],
            "Practices": [
                "Version control systems like Git track changes and enable collaboration on code.",
                "Automated testing includes unit tests, integration tests, and end-to-end tests.",
                "Continuous integration servers automatically build and test code on every commit.",
                "Configuration management tools like Ansible, Puppet, and Chef automate infrastructure provisioning.",
                "Container orchestration with Kubernetes manages deployment and scaling of containerized applications.",
            ],
            "Tools": [
                "Jenkins is an open-source automation server that enables continuous integration and delivery.",
                "GitLab CI/CD provides integrated version control and CI/CD capabilities.",
                "GitHub Actions automates workflows directly from GitHub repositories.",
                "Terraform is an infrastructure as code tool for building, changing, and versioning infrastructure.",
                "Prometheus and Grafana are commonly used for monitoring and visualization.",
            ],
            "Culture": [
                "Blameless postmortems focus on learning from failures rather than assigning blame.",
                "Shared responsibility means both developers and operations are accountable for the system's success.",
                "Automation eliminates manual, error-prone tasks and increases consistency.",
                "Experimentation and learning are encouraged to continuously improve processes.",
                "Small, frequent changes reduce risk and enable faster feedback.",
            ],
        }
    },
    "Microservices": {
        "url": "https://en.wikipedia.org/wiki/Microservices",
        "sections": {
            "Overview": [
                "Microservices is an architectural style that structures an application as a collection of loosely coupled services.",
                "Each service implements a specific business capability and can be developed, deployed, and scaled independently.",
                "Microservices communicate through well-defined APIs, typically using HTTP/REST or messaging protocols.",
                "The term was first used at a workshop of software architects near Venice in 2011.",
                "Microservices evolved from service-oriented architecture (SOA) with an emphasis on smaller, more focused services.",
            ],
            "Characteristics": [
                "Services are organized around business capabilities rather than technical concerns.",
                "Each service owns its data and can choose the most appropriate database technology.",
                "Services can be deployed independently, enabling continuous delivery.",
                "Services are designed for failure, with graceful degradation and fault tolerance built in.",
                "Decentralized governance allows each team to choose their own tools and technologies.",
            ],
            "Benefits": [
                "Improved scalability allows individual services to be scaled based on their specific needs.",
                "Technology flexibility enables using the best technology for each service's requirements.",
                "Faster development cycles result from smaller, focused codebases and independent deployments.",
                "Better fault isolation means a failure in one service doesn't bring down the entire system.",
                "Easier maintenance comes from smaller codebases that are easier to understand and modify.",
            ],
            "Challenges": [
                "Distributed system complexity introduces challenges in debugging, testing, and monitoring.",
                "Network latency between services can impact overall system performance.",
                "Data consistency across services requires careful design and eventual consistency patterns.",
                "Service discovery enables services to find and communicate with each other dynamically.",
                "Operational overhead increases with the number of services to deploy and manage.",
            ],
            "Patterns": [
                "API Gateway provides a single entry point for all clients, routing requests to appropriate services.",
                "Service mesh manages service-to-service communication with features like load balancing and encryption.",
                "Circuit breaker prevents cascading failures by stopping requests to failing services.",
                "Saga pattern manages distributed transactions across multiple services.",
                "Event sourcing captures all changes to application state as a sequence of events.",
            ],
        }
    },
}

# Synthetic conversations (original demo data)
SYNTHETIC_CONVERSATIONS = {
    'react_debugging': [
        "I'm getting a 'Cannot read property of undefined' error in my React component",
        "The issue is that the user object is null on first render before the API call completes",
        "We fixed it by adding optional chaining: user?.name and also adding a loading state",
        "The component now renders correctly with a loading spinner while fetching data",
    ],
    'python_optimization': [
        "The data processing script is taking 45 minutes to run on 1 million records",
        "Profiling showed 80% of time is spent in the pandas merge operation",
        "We switched from iterrows() to vectorized operations - 10x speedup",
        "After all optimizations the script now runs in 3 minutes instead of 45",
    ],
    'kubernetes_issues': [
        "The pods keep crashing with OOMKilled status after about 30 minutes",
        "Memory limits were set to 512Mi but the Java app needs at least 1Gi",
        "Increased memory limits to 1.5Gi and set JVM heap to 1Gi with -Xmx1g",
        "The cluster is now stable with 99.9% uptime over the past week",
    ],
    'database_migration': [
        "Planning migration from MySQL 5.7 to PostgreSQL 14 for better JSON support",
        "Created a migration script using pgloader for automatic type conversions",
        "Performance testing showed PostgreSQL queries are 30% faster for JSONB",
        "Migration completed successfully with only 15 minutes of downtime",
    ],
    'ml_training': [
        "Training a sentiment analysis model on 500K customer reviews",
        "Switched to DistilBERT which is 60% faster with only 3% accuracy drop",
        "Fine-tuning improved F1 score from 0.82 to 0.91 on domain data",
        "A/B testing shows 15% improvement in customer satisfaction prediction",
    ],
    'security_audit': [
        "Security scan found SQL injection vulnerability in the search endpoint",
        "Switched to parameterized queries to fix the injection issue",
        "Password hashing upgraded from MD5 to bcrypt with cost factor 12",
        "Passed the penetration test with no critical findings",
    ],
}


# =============================================================================
# Global State
# =============================================================================

embedder = None
index = None
current_dataset = None


def initialize_topics(scale=1, progress=gr.Progress()):
    """Index the topic paragraphs.

    Args:
        scale: how many copies of every topic to index (1 = 545 paragraphs)
    """
    global embedder, index, current_dataset

    progress(0, desc="Loading embedding model...")
    if embedder is None:
        embedder = SentenceTransformer('all-MiniLM-L6-v2')

    progress(0.1, desc="Creating HAT index...")
    index = HATIndex(dims=384)
    current_dataset = "topics"

    texts_to_embed = []
    text_meta = []

    # Each topic is a session and each section a document. With scale > 1 every
    # topic is indexed again as another session, so the index grows but holds
    # copies of the same paragraphs.
    for repeat in range(int(scale)):
        session_suffix = f" (context {repeat+1})" if scale > 1 else ""
        for article_name, article_data in TOPIC_ARTICLES.items():
            for section_name, paragraphs in article_data['sections'].items():
                for para in paragraphs:
                    texts_to_embed.append(para)
                    text_meta.append({
                        'article': article_name + session_suffix,
                        'article_base': article_name,
                        'section': section_name,
                        'url': article_data['url'],
                        'repeat': repeat,
                    })

    total = len(texts_to_embed)
    progress(0.2, desc=f"Embedding {total:,} paragraphs...")

    # Batch embedding for efficiency
    batch_size = 256
    all_embeddings = []
    for i in range(0, total, batch_size):
        batch = texts_to_embed[i:i+batch_size]
        batch_emb = embedder.encode(batch, normalize_embeddings=True, show_progress_bar=False)
        all_embeddings.extend(batch_emb)
        progress(0.2 + 0.6 * (i + len(batch)) / total, desc=f"Embedding {min(i+batch_size, total):,}/{total:,}...")

    embeddings = np.array(all_embeddings)

    progress(0.85, desc="Building HAT index...")
    current_article = None
    current_section = None

    for text, meta, emb in zip(texts_to_embed, text_meta, embeddings):
        if meta['article'] != current_article:
            index.new_session()
            index.current_session['name'] = meta['article']
            current_article = meta['article']
            current_section = None

        if meta['section'] != current_section:
            index.new_document(name=meta['section'])
            current_section = meta['section']

        index.add(emb, text, meta)

    stats = index.stats()
    progress(1.0, desc="Done!")

    # Only show unique articles in the list
    articles_list = "\n".join([f"- [{name}]({data['url']})" for name, data in TOPIC_ARTICLES.items()])

    scale_note = f"\n\n*Scale: {int(scale)} copies of every topic, so results repeat*" if scale > 1 else ""

    return f"""✅ **Topic paragraphs indexed**

📊 **Index Statistics:**
- Sessions (topics): {stats['sessions']:,}
- Documents (sections): {stats['documents']:,}
- Chunks (paragraphs): {stats['chunks']:,}
- Estimated tokens: {stats['tokens_est']:,} (paragraphs x 30){scale_note}

📚 **Topics** (each links to its Wikipedia article for reading; the paragraphs were written for this demo and mostly do not use its wording):
{articles_list}

🎯 **Try asking:**
- "What is machine learning?"
- "How does Python handle memory management?"
- "What are the main features of Kubernetes?"
- "Explain public-key cryptography"
- "What is REST API design?"
"""


def initialize_synthetic(num_sessions=100, progress=gr.Progress()):
    """Initialize with synthetic conversations."""
    global embedder, index, current_dataset

    progress(0, desc="Loading embedding model...")
    if embedder is None:
        embedder = SentenceTransformer('all-MiniLM-L6-v2')

    progress(0.2, desc="Creating conversation history...")
    index = HATIndex(dims=384)
    current_dataset = "synthetic"

    filler_topics = [
        "Discussed project timeline and milestone updates",
        "Reviewed code changes and provided feedback",
        "Sprint planning session for upcoming features",
        "Team sync about infrastructure monitoring",
        "Documentation updates for the API",
    ]

    conv_keys = list(SYNTHETIC_CONVERSATIONS.keys())
    placements = {}
    for i, key in enumerate(conv_keys):
        session_idx = (i * num_sessions) // len(conv_keys)
        placements[session_idx] = key

    texts_to_embed = []
    text_meta = []

    for session_idx in range(num_sessions):
        for doc_idx in range(3):
            if session_idx in placements and doc_idx == 0:
                conv_key = placements[session_idx]
                for chunk_text in SYNTHETIC_CONVERSATIONS[conv_key]:
                    texts_to_embed.append(chunk_text)
                    text_meta.append({
                        'session': session_idx,
                        'doc': doc_idx,
                        'conv_key': conv_key,
                    })
            else:
                for _ in range(3):
                    texts_to_embed.append(random.choice(filler_topics))
                    text_meta.append({
                        'session': session_idx,
                        'doc': doc_idx,
                        'conv_key': None,
                    })

    progress(0.4, desc=f"Embedding {len(texts_to_embed)} messages...")
    embeddings = embedder.encode(texts_to_embed, normalize_embeddings=True, show_progress_bar=False)

    progress(0.8, desc="Building HAT index...")
    current_session = -1
    current_doc = -1

    for text, meta, emb in zip(texts_to_embed, text_meta, embeddings):
        if meta['session'] != current_session:
            index.new_session()
            index.current_session['name'] = f"Conversation {meta['session']}"
            current_session = meta['session']
            current_doc = -1
        if meta['doc'] != current_doc:
            index.new_document()
            current_doc = meta['doc']

        index.add(emb, text, meta)

    stats = index.stats()
    progress(1.0, desc="Done!")

    return f"""✅ **Synthetic Demo Ready!**

📊 **Index Statistics:**
- Conversations (Sessions): {stats['sessions']}
- Topics (Documents): {stats['documents']}
- Messages (Chunks): {stats['chunks']}
- Estimated tokens: {stats['tokens_est']:,} (messages x 30)

🎯 **Try asking about:**
- React debugging
- Python optimization
- Kubernetes issues
- Database migration
- ML model training
- Security vulnerabilities
"""


def search_memory(query: str):
    """Search the indexed content."""
    global embedder, index, current_dataset

    if index is None or embedder is None:
        return "⚠️ Please initialize a demo first!", ""

    if not query.strip():
        return "Please enter a question.", ""

    # Embed and search
    start = time.time()
    query_emb = embedder.encode(query, normalize_embeddings=True)
    results = index.search(query_emb, k=5)
    search_time = (time.time() - start) * 1000

    stats = index.stats()

    # Format results
    stats_text = f"🔍 **Embedding the question and searching took {search_time:.2f} ms** | The index holds {stats['chunks']:,} passages in {stats['sessions']} sessions ({'topics' if current_dataset == 'topics' else 'conversations'})"

    results_text = "### 📋 Retrieved Context:\n\n"
    for i, r in enumerate(results):
        if current_dataset == "topics":
            source = f"**{r['session_name']}** → {r['doc_name']}"
            url = r['metadata'].get('url', '')
            if url:
                source = f"[{r['session_name']}]({url}) → {r['doc_name']}"
        else:
            source = f"**{r['session_name']}**"

        results_text += f"**[{i+1}]** Score: {r['score']:.3f} | {source}\n"
        results_text += f"> {r['text']}\n\n"

    return stats_text, results_text


# =============================================================================
# Gradio Interface
# =============================================================================

with gr.Blocks(title="Infinite Context Demo") as demo:
    gr.Markdown("""
    # 🧠 Infinite Context - Demo

    **Chat memory for local models: store messages in a HAT index and find the few that match a question.**

    This page runs a Python re-implementation of HAT (Hierarchical Attention Tree) and shows the
    passages it retrieves. No model writes an answer, and retrieval quality is not scored here.

    ---
    """)

    with gr.Tabs():
        with gr.TabItem("📚 Topic paragraphs"):
            gr.Markdown("""
            ### Short paragraphs about 22 technical topics
            545 paragraphs: one session per topic, one document per section. Each topic links
            to its Wikipedia article for further reading; the paragraphs were written for this
            demo and mostly do not use the articles' wording.

            **Scale** indexes every topic that many times, so the index grows but holds copies.
            """)

            with gr.Row():
                wiki_scale = gr.Slider(
                    minimum=1, maximum=10, value=1, step=1,
                    label="Scale (copies of every topic: 1 = 545 paragraphs, 10 = 5,450)",
                    info="More copies make a larger index of repeated paragraphs"
                )
                wiki_init_btn = gr.Button("🚀 Index topic paragraphs", variant="primary", size="lg")

            wiki_status = gr.Markdown()

            wiki_init_btn.click(
                fn=initialize_topics,
                inputs=[wiki_scale],
                outputs=[wiki_status]
            )

        with gr.TabItem("💬 Synthetic Conversations"):
            gr.Markdown("""
            ### Simulated conversation history
            This demo generates synthetic but semantically meaningful tech conversations.
            """)

            with gr.Row():
                num_sessions = gr.Slider(
                    minimum=50, maximum=500, value=100, step=50,
                    label="Number of Conversations"
                )
                synth_init_btn = gr.Button("🚀 Initialize", variant="primary")

            synth_status = gr.Markdown()

            synth_init_btn.click(
                fn=initialize_synthetic,
                inputs=[num_sessions],
                outputs=[synth_status]
            )

    gr.Markdown("---")
    gr.Markdown("### 🔍 Search")

    query_input = gr.Textbox(
        label="Your Question",
        placeholder="What is machine learning? / How did we fix the React error?",
        lines=2
    )
    search_btn = gr.Button("🔍 Search Memory", variant="primary", size="lg")

    stats_output = gr.Markdown()
    results_output = gr.Markdown()

    search_btn.click(
        fn=search_memory,
        inputs=[query_input],
        outputs=[stats_output, results_output]
    )

    query_input.submit(
        fn=search_memory,
        inputs=[query_input],
        outputs=[stats_output, results_output]
    )

    gr.Markdown("""
    ---

    ### What this demo does not show

    - Whether a model answers better with the retrieved passages: no model runs here.
    - How often HAT misses a passage an exhaustive search would find: not measured here.
    - Speed of the Rust index: this page runs a Python version, and the time shown
      includes embedding the question.

    Recorded runs of the Rust version, with their conditions, are in the
    [GitHub README](https://github.com/Lumi-node/infinite-context#results).

    ### 🔗 Links

    - [GitHub Repository](https://github.com/Lumi-node/infinite-context)
    - [Docker Image](https://hub.docker.com/r/andrewmang/infinite-context)

    ---
    *Built with HAT (Hierarchical Attention Tree) • MIT License*
    """)


# Gradio 6 takes the theme in launch(), not in the Blocks constructor.
if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
