
import { StatusBar } from "expo-status-bar";
import {
  StyleSheet,
  View,
  SafeAreaView,
  KeyboardAvoidingView,
  Platform,
} from "react-native";
import { useState } from "react";

import Header from "./src/components/Header";
import Chatbox from "./src/components/Chatbox";
import Messages from "./src/components/Messages";
import { askAgriGPT } from "./src/services/Api";

export default function App() {
  const [messages, setMessages] = useState([
    {
      id: "welcome",
      role: "assistant",
      text: "Hi, I'm FasalVaani. Ask me anything about crops, soil, weather, or farming best practices.",
    },
  ]);

  const [isTyping, setIsTyping] = useState(false);

  async function addMessage(text) {
    const userMessage = {
      id: Date.now().toString(),
      role: "user",
      text,
    };

    setMessages((prev) => [...prev, userMessage]);
    setIsTyping(true);

    try {
      const answer = await askAgriGPT(text);

      const assistantMessage = {
        id: `${Date.now()}-assistant`,
        role: "assistant",
        text: answer,
      };

      setMessages((prev) => [...prev, assistantMessage]);
    } catch (error) {
      const errorMessage = {
        id: `${Date.now()}-error`,
        role: "assistant",
        text: "Sorry, I couldn't connect to FasalVaani right now. Please check your internet connection and try again.",
      };

      setMessages((prev) => [...prev, errorMessage]);
    } finally {
      setIsTyping(false);
    }
  }

  return (
    <SafeAreaView style={styles.container}>
      <StatusBar style="light" />

      <Header title="FasalVaani" />

      <KeyboardAvoidingView
        style={styles.flex}
        behavior={Platform.OS === "ios" ? "padding" : undefined}
        keyboardVerticalOffset={Platform.OS === "ios" ? 90 : 0}
      >
        <View style={styles.flex}>
          <Messages messages={messages} isTyping={isTyping} />
        </View>

        <Chatbox onSend={addMessage} />
      </KeyboardAvoidingView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: "#212121",
  },
  flex: {
    flex: 1,
  },
});
