import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
from langchain_core.messages import HumanMessage
from backend.database import cleanup_old_threads, save_thread_metadata, retrieve_all_threads
from backend.langgraph_backend_postgress import checkpointer, graph, message_text
import uuid

## utility functions
def generate_thread_id():
    thread_id = uuid.uuid4()
    return thread_id


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(st.session_state['thread_id'])
    st.session_state['message_history'] = []

def add_thread(thread_id):
    threads = st.session_state['chat_threads']
    unique_threads = []
    seen_thread_ids = set()
    for existing_thread_id in threads:
        thread_key = str(existing_thread_id)
        if thread_key not in seen_thread_ids:
            unique_threads.append(existing_thread_id)
            seen_thread_ids.add(thread_key)

    if str(thread_id) not in seen_thread_ids:
        unique_threads.append(thread_id)

    st.session_state['chat_threads'] = unique_threads
    
def load_conversation(thread_id):
    state = graph.get_state(config={'configurable': {'thread_id': thread_id}})
    return state.values.get('messages', [])


#### Session State 
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []


if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'chat_threads' not in st.session_state:
    threads = retrieve_all_threads()

    st.session_state['chat_threads'] = [
        thread['thread_id'] for thread in threads
    ]

    st.session_state['thread_titles'] = {
        thread['thread_id']: thread['title']
        for thread in threads
    }

add_thread(st.session_state['thread_id'])

### side bar
st.sidebar.title('Study Buddy....')

if st.sidebar.button('New Chat'):
    reset_chat()

st.sidebar.header('Conversation History')


for thread_id in st.session_state['chat_threads']:

    title = st.session_state['thread_titles'].get(

        thread_id, str(thread_id)[:8]

    )

    if st.sidebar.button(title, key=str(thread_id)):
        st.session_state['thread_id'] = thread_id
        messages = load_conversation(thread_id)

        temp_messages = []

        for message in messages:
            if isinstance(message,HumanMessage):
                role = 'user'
            else:role='assistant'
            temp_messages.append({'role': role, 'content': message_text(message.content)})

        st.session_state['message_history'] = temp_messages



# loading the conversation history
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])


user_input = st.chat_input('Type here')

if user_input:

    if st.session_state['thread_id'] not in st.session_state['thread_titles']:
        title = user_input[:30]
        st.session_state['thread_titles'][st.session_state['thread_id']] = title
    else:
        title = st.session_state['thread_titles'][st.session_state['thread_id']]

    save_thread_metadata(st.session_state['thread_id'], title)
    # first add the message to message_history
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)

    CONFIG = {'configurable': {'thread_id': st.session_state['thread_id']}}
    
    with st.chat_message('assistant'):
        ai_message = st.write_stream(
            message_text(message_chunk.content)
            for message_chunk, metadata in graph.stream(
                {'messages': [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode='messages',
            )
            if message_text(message_chunk.content)
        )

    # Add assistant response to history
    st.session_state['message_history'].append(
        {'role': 'assistant', 'content': ai_message}
    )

    threads = cleanup_old_threads(st.session_state['thread_id'], checkpointer)
    st.session_state['chat_threads'] = [thread['thread_id'] for thread in threads]
    st.session_state['thread_titles'] = {
        thread['thread_id']: thread['title'] for thread in threads
    }
    st.rerun()
