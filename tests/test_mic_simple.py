import speech_recognition as sr

def test_microphone():
    r = sr.Recognizer()
    mic = sr.Microphone()
    
    print("Checking available microphones...")
    print(f"Microphone found: {mic}")
    
    with mic as source:
        print("Adjusting for background noise... (wait 2 seconds)")
        r.adjust_for_ambient_noise(source, duration=2)
        
        print("\n🎤 SPEAK NOW! (You have 5 seconds)")
        print("Say something like 'hello' or 'webcam'\n")
        
        try:
            audio = r.listen(source, timeout=5, phrase_time_limit=5)
            print("✅ Audio captured! Recognizing...")
            
            text = r.recognize_google(audio)
            print(f"\n✅ You said: '{text}'")
            return text
            
        except sr.WaitTimeoutError:
            print("❌ No speech detected. Try speaking louder!")
        except sr.UnknownValueError:
            print("❌ Google couldn't understand. Speak clearly!")
        except sr.RequestError:
            print("❌ Internet connection required!")
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    print("="*50)
    print("MICROPHONE TEST (PyAudio Version)")
    print("="*50)
    test_microphone()