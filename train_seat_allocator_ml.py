import pandas as pd
import numpy as np
import random
from datetime import datetime
import os
import pickle
from collections import defaultdict
import json

class BitMapSeatManager:
    def __init__(self, total_seats=72, route_segments=5):
        self.total_seats = total_seats
        self.route_segments = route_segments
        self.seat_bitmaps = [0] * total_seats
        self.segment_mask = (1 << route_segments) - 1
        
    def is_seat_available(self, seat_id, segment_mask):
        return (self.seat_bitmaps[seat_id] & segment_mask) == 0
    
    def book_seat(self, seat_id, segment_mask):
        if self.is_seat_available(seat_id, segment_mask):
            self.seat_bitmaps[seat_id] |= segment_mask
            return True
        return False
    
    def get_available_seats(self, segment_mask):
        available = []
        for seat_id in range(self.total_seats):
            if self.is_seat_available(seat_id, segment_mask):
                available.append(seat_id)
        return available

class RLSeatAllocator:
    def __init__(self, learning_rate=0.1, epsilon=0.1, discount_factor=0.9):
        self.learning_rate = learning_rate
        self.epsilon = epsilon
        self.discount_factor = discount_factor
        
        self.q_table = defaultdict(lambda: defaultdict(float))
        
        self.state_features = ['age_group', 'gender', 'pwd_status', 'time_of_day', 'occupancy']
        
        self.actions = ['Lower', 'Middle', 'Upper', 'Side Lower', 'Side Upper']
        
        self.load_model()
    
    def get_state(self, passenger_info, current_occupancy):
        age_group = 'senior' if passenger_info['age'] >= 60 else 'adult' if passenger_info['age'] >= 18 else 'child'
        time_of_day = datetime.now().hour // 6
        occupancy_level = 'low' if current_occupancy < 0.3 else 'medium' if current_occupancy < 0.7 else 'high'
        
        state = f"{age_group}_{passenger_info['gender']}_{passenger_info['pwd_status']}_{time_of_day}_{occupancy_level}"
        return state
    
    def choose_action(self, state, available_berths):
        if random.random() < self.epsilon:
            return random.choice(available_berths) if available_berths else None
        else:
            best_action = None
            best_value = float('-inf')
            
            for action in available_berths:
                if self.q_table[state][action] > best_value:
                    best_value = self.q_table[state][action]
                    best_action = action
            
            return best_action if best_action else (available_berths[0] if available_berths else None)
    
    def update_q_value(self, state, action, reward, next_state):
        current_q = self.q_table[state][action]
        max_next_q = max(self.q_table[next_state].values()) if self.q_table[next_state] else 0
        
        new_q = current_q + self.learning_rate * (reward + self.discount_factor * max_next_q - current_q)
        self.q_table[state][action] = new_q
    
    def calculate_reward(self, passenger_info, allocated_berth, satisfaction_score):
        base_reward = satisfaction_score
        
        if allocated_berth:
            age = passenger_info['age']
            gender = passenger_info['gender'].lower()
            pwd_status = passenger_info['pwd_status'].lower()
            
            if age >= 60 or pwd_status == 'yes':
                if allocated_berth in ['Lower', 'Side Lower']:
                    base_reward += 20
                else:
                    base_reward -= 10
            
            elif gender == 'female':
                if allocated_berth in ['Lower', 'Side Lower', 'Side Upper']:
                    base_reward += 10
                elif allocated_berth == 'Upper':
                    base_reward -= 5
            
            elif gender == 'male':
                if allocated_berth in ['Upper', 'Side Upper']:
                    base_reward += 10
                elif allocated_berth in ['Lower', 'Side Lower']:
                    base_reward -= 3
        
        return base_reward
    
    def save_model(self):
        with open('rl_model.pkl', 'wb') as f:
            pickle.dump(dict(self.q_table), f)
    
    def load_model(self):
        try:
            with open('rl_model.pkl', 'rb') as f:
                loaded_q_table = pickle.load(f)
                self.q_table = defaultdict(lambda: defaultdict(float), loaded_q_table)
        except FileNotFoundError:
            pass

class EnhancedTrainSeatAllocator:
    def __init__(self):
        self.berth_mapping = {
            1: ('Lower', 1),
            2: ('Middle', 1),
            3: ('Upper', 1),
            4: ('Lower', 1),
            5: ('Middle', 1),
            6: ('Upper', 1),
            7: ('Side Lower', 1),
            8: ('Side Upper', 1),
        }
        
        self.complete_mapping = {}
        self.seat_to_berth = {}
        for cabin in range(9):
            for seat in range(1, 9):
                actual_seat = seat + (cabin * 8)
                berth_type, _ = self.berth_mapping[seat]
                self.complete_mapping[actual_seat] = berth_type
                self.seat_to_berth[actual_seat - 1] = berth_type
        
        self.bitmap_manager = BitMapSeatManager(total_seats=72)
        self.rl_allocator = RLSeatAllocator()
        self.allocated_seats = {berth: 0 for berth in set(self.complete_mapping.values())}
        self.csv_file = 'train_bookings_ml.csv'
        self.booking_history = []
        
        self.initialize_csv()
    
    def initialize_csv(self):
        if not os.path.exists(self.csv_file):
            df = pd.DataFrame(columns=[
                'Passenger_Name', 'Age', 'Gender', 'PWD_Status', 
                'Berth_Allocated', 'Booking_Time', 'Seat_Number', 'Cabin_Number',
                'ML_Confidence', 'Satisfaction_Score'
            ])
            df.to_csv(self.csv_file, index=False)
    
    def get_current_occupancy(self):
        total_seats = 72
        occupied_seats = sum(self.allocated_seats.values())
        return occupied_seats / total_seats if total_seats > 0 else 0
    
    def get_available_berths(self, segment_mask=0b11111):
        available_berths = []
        
        for berth_type in set(self.complete_mapping.values()):
            berth_seats = [seat_id for seat_id, berth in self.seat_to_berth.items() if berth == berth_type]
            
            for seat_id in berth_seats:
                if self.bitmap_manager.is_seat_available(seat_id, segment_mask):
                    if berth_type not in available_berths:
                        available_berths.append(berth_type)
                    break
        
        return available_berths
    
    def get_seat_number(self, seat_id):
        return seat_id + 1
    
    def save_booking_ml(self, name, age, gender, pwd_status, berth, seat_number, seat_id, ml_confidence, satisfaction_score):
        cabin_number = ((seat_id + 1) - 1) // 8 + 1
        
        booking_data = {
            'Passenger_Name': name,
            'Age': age,
            'Gender': gender,
            'PWD_Status': pwd_status,
            'Berth_Allocated': berth,
            'Booking_Time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'Seat_Number': seat_number,
            'Cabin_Number': cabin_number,
            'ML_Confidence': round(ml_confidence, 3),
            'Satisfaction_Score': round(satisfaction_score, 2)
        }
        
        df = pd.read_csv(self.csv_file)
        
        new_row = pd.DataFrame([booking_data])
        df = pd.concat([df, new_row], ignore_index=True)
        
        df.to_csv(self.csv_file, index=False)
        
        self.booking_history.append(booking_data)
    
    def get_ml_analytics(self):
        try:
            df = pd.read_csv(self.csv_file)
            if df.empty:
                return "No booking data available for analytics."
            
            analytics = {
                'total_bookings': len(df),
                'average_ml_confidence': df['ML_Confidence'].mean(),
                'average_satisfaction': df['Satisfaction_Score'].mean(),
                'berth_distribution': df['Berth_Allocated'].value_counts().to_dict(),
                'senior_citizen_lower_berth_rate': 0,
                'pwd_lower_berth_rate': 0
            }
            
            senior_bookings = df[df['Age'] >= 60]
            if not senior_bookings.empty:
                senior_lower = senior_bookings[senior_bookings['Berth_Allocated'].isin(['Lower', 'Side Lower'])]
                analytics['senior_citizen_lower_berth_rate'] = len(senior_lower) / len(senior_bookings)
            
            pwd_bookings = df[df['PWD_Status'].str.lower() == 'yes']
            if not pwd_bookings.empty:
                pwd_lower = pwd_bookings[pwd_bookings['Berth_Allocated'].isin(['Lower', 'Side Lower'])]
                analytics['pwd_lower_berth_rate'] = len(pwd_lower) / len(pwd_bookings)
            
            return analytics
        except Exception as e:
            return f"Error generating analytics: {str(e)}"
    
    def display_bookings(self):
        try:
            df = pd.read_csv(self.csv_file)
            return df
        except FileNotFoundError:
            return pd.DataFrame()

    def get_berth_priority(self, passenger_info, available_berths):
        age = passenger_info['age']
        gender = passenger_info['gender'].lower()
        pwd_status = passenger_info['pwd_status'].lower()
        
        priority_order = []
        
        if age >= 60 or pwd_status == 'yes':
            priority_order = ['Lower', 'Side Lower', 'Middle', 'Upper', 'Side Upper']
        
        elif gender == 'female':
            priority_order = ['Lower', 'Side Lower', 'Side Upper', 'Middle', 'Upper']
        
        elif gender == 'male':
            priority_order = ['Upper', 'Side Upper', 'Middle', 'Lower', 'Side Lower']
        
        else:
            priority_order = ['Lower', 'Middle', 'Upper', 'Side Lower', 'Side Upper']
        
        available_priority = [berth for berth in priority_order if berth in available_berths]
        
        return available_priority if available_priority else available_berths
    
    def collect_user_feedback(self, allocated_berth, passenger_info):
        print(f"\nYou have been allocated: {allocated_berth}")
        print("Please rate your satisfaction with this allocation:")
        print("1 - Very Dissatisfied")
        print("2 - Dissatisfied")
        print("3 - Neutral")
        print("4 - Satisfied")
        print("5 - Very Satisfied")
        
        while True:
            try:
                feedback = int(input("Enter your rating (1-5): "))
                if 1 <= feedback <= 5:
                    break
                else:
                    print("Please enter a number between 1 and 5.")
            except ValueError:
                print("Please enter a valid number.")
        
        satisfaction_score = (feedback - 1) * 2.5
        
        return satisfaction_score
    
    def allocate_seat_ml(self, name, age, gender, pwd_status, segment_mask=0b11111):
        passenger_info = {
            'age': age,
            'gender': gender.lower(),
            'pwd_status': pwd_status.lower()
        }
        
        current_occupancy = self.get_current_occupancy()
        
        available_berths = self.get_available_berths(segment_mask)
        if not available_berths:
            return {'message': 'No seats available', 'berth': None}
        
        priority_berths = self.get_berth_priority(passenger_info, available_berths)
        
        state = self.rl_allocator.get_state(passenger_info, current_occupancy)
        
        if random.random() < 0.7 and priority_berths:
            chosen_berth = priority_berths[0]
        else:
            chosen_berth = self.rl_allocator.choose_action(state, available_berths)
        
        if not chosen_berth:
            return {'message': 'Could not allocate seat', 'berth': None}
        
        allocated_seat_id = None
        for seat_id, berth in self.seat_to_berth.items():
            if berth == chosen_berth and self.bitmap_manager.is_seat_available(seat_id, segment_mask):
                if self.bitmap_manager.book_seat(seat_id, segment_mask):
                    allocated_seat_id = seat_id
                    break
        
        if allocated_seat_id is None:
            return {'message': 'Seat allocation failed', 'berth': None}
        
        priority_match = chosen_berth in priority_berths[:2]
        ml_confidence = 0.8 + (0.2 * random.random()) if priority_match else 0.5 + (0.3 * random.random())
        
        self.allocated_seats[chosen_berth] += 1
        
        seat_number = self.get_seat_number(allocated_seat_id)
        
        satisfaction_score = self.collect_user_feedback(chosen_berth, passenger_info)
        
        self.save_booking_ml(name, age, gender, pwd_status, chosen_berth, 
                           seat_number, allocated_seat_id, ml_confidence, satisfaction_score)
        
        next_state = self.rl_allocator.get_state(passenger_info, self.get_current_occupancy())
        reward = self.rl_allocator.calculate_reward(passenger_info, chosen_berth, satisfaction_score)
        self.rl_allocator.update_q_value(state, chosen_berth, reward, next_state)
        self.rl_allocator.save_model()
        
        return {
            'message': 'Seat allocated successfully',
            'berth': chosen_berth,
            'seat_number': seat_number,
            'ml_confidence': ml_confidence,
            'satisfaction_score': satisfaction_score,
            'user_feedback': satisfaction_score
        }

def main():
    allocator = EnhancedTrainSeatAllocator()
    print("ML-Enhanced Train Seat Allocation System Initialized!")
    print("Features: Reinforcement Learning + Bitmap Seat Management\n")
    
    while True:
        print("\n=== NEW BOOKING (ML-Enhanced) ===")
        name = input("Enter passenger name (or type 'exit' to quit, 'analytics' for ML stats): ")
        
        if name.strip().lower() == 'exit':
            break
        elif name.strip().lower() == 'analytics':
            analytics = allocator.get_ml_analytics()
            print("\n=== ML ANALYTICS ===")
            if isinstance(analytics, dict):
                for key, value in analytics.items():
                    print(f"{key.replace('_', ' ').title()}: {value}")
            else:
                print(analytics)
            continue
        
        try:
            age = int(input("Enter age: "))
        except ValueError:
            print("Invalid age. Please enter a number.")
            continue
            
        gender = input("Enter gender (Male/Female): ")
        pwd = input("PWD status (Yes/No): ")
        
        result = allocator.allocate_seat_ml(name, age, gender, pwd)
        
        print(f"\nBooking Result: {result['message']}")
        if result['berth']:
            print(f"Allocated Berth: {result['berth']}")
            print(f"Seat Number: {result['seat_number']}")
            if 'ml_confidence' in result:
                print(f"ML Confidence: {result['ml_confidence']:.2%}")
            if 'satisfaction_score' in result:
                print(f"Predicted Satisfaction: {result['satisfaction_score']:.1f}/10")
        print("-" * 60)
        
        show_more = input("Show all bookings so far? (y/n): ")
        if show_more.strip().lower() == 'y':
            bookings_df = allocator.display_bookings()
            if not bookings_df.empty:
                print(bookings_df.to_string(index=False))
            else:
                print("No bookings found.")
    
    print("\n=== FINAL ML ANALYTICS ===")
    final_analytics = allocator.get_ml_analytics()
    if isinstance(final_analytics, dict):
        for key, value in final_analytics.items():
            print(f"{key.replace('_', ' ').title()}: {value}")
    else:
        print(final_analytics)

if __name__ == "__main__":
    main()