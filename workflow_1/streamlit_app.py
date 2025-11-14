import streamlit as st
from script import agent

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_query = st.chat_input("Type your message...")


if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    def stream_answer():
        status_mode = False  
        status_box = None   

        for event in agent.stream(
            {"messages": st.session_state.messages},
            stream_mode="values",
        ):
            msg = event["messages"][-1]

            if msg.type == "ai" and msg.tool_calls:

                if not status_mode:
                    status_box = st.status("AI Thinking...", expanded=True)
                    status_mode = True

                for i in msg.tool_calls:
                    with status_box:
                        st.write(f"AI Calling {i['name']}")

                continue

            elif msg.type == "ai" and not msg.tool_calls:
                if status_mode and status_box:
                    status_box.update(
                        label="AI complete!",
                        state="complete",
                        expanded=False,
                    )
                    status_mode = False

                yield msg.content

    with st.chat_message("assistant"):
        assistant_reply = st.write_stream(stream_answer())

    st.session_state.messages.append({"role": "assistant", "content": assistant_reply})
